"""Cold structural-search trials and optional untimed search instrumentation."""

# ruff: noqa: INP001 - benchmark helpers are not an installed package

import dataclasses
import functools
import typing
from collections import Counter
from contextlib import ExitStack
from unittest.mock import patch

from structural_models import build_model, expected_value

from bilt._backend._case import BackendCase
from bilt._backend._python._backend import PYTHON_BACKEND
from bilt.core._errors import BiltAnalysisError
from bilt.core._evaluation_context import EvaluationContext
from bilt.core._evaluation_request import EvaluationRequest
from bilt.core._structural_analysis._causalization_block_solver import _backend as scc
from bilt.core._structural_analysis._causalization_block_solver import _candidate_search as scc_search
from bilt.core._structural_analysis._causalization_block_solver import _expanded_planning as scc_expanded_planning
from bilt.core._structural_analysis._causalization_block_solver import _expanded_search as scc_expanded_search
from bilt.core._structural_analysis._causalization_block_solver import _planning as scc_planning
from bilt.core._structural_analysis._causalization_block_solver import _settle_assignments as scc_settlement
from bilt.core._structural_analysis._causalization_block_solver._errors import (
    BiltExecutionPlanError,
)
from bilt.core._structural_analysis._causalization_block_solver._structural_validation import validate_request_structure
from bilt.core._structural_analysis._exhaustive import _backend as exhaustive
from bilt.core._structural_analysis._exhaustive._backend import ExhaustiveStructuralAnalyser
from bilt.core._structural_analysis._exhaustive._bipartite import BipartiteGraph
from bilt.core._system import _implementation as implementation_module
from bilt.symbolic._domains import Domain

if typing.TYPE_CHECKING:
    from collections.abc import Callable

    from bilt import Implementation
    from bilt._native import NativePlanningSession, NativeTargetSettlement
    from bilt.core._structural_analysis._causalization_block_solver._structural_validation import ValidatedStructure


@dataclasses.dataclass(frozen=True)
class SearchCase:
    """One cell of the existing structural-search matrix."""

    solver: str
    layout: str
    coupled: bool
    depth: int
    rectangular: bool


@dataclasses.dataclass
class SearchTrial:
    """One fresh model, solver selection and evaluation context."""

    case: SearchCase
    implementation: Implementation
    request: EvaluationRequest
    resources: ExitStack
    result: BackendCase | BiltAnalysisError | None = None
    checked: bool = False
    closed: bool = False

    @classmethod
    def prepare(cls, case: SearchCase) -> typing.Self:
        """Build fixtures and enter their contexts before timing begins."""
        resources = ExitStack()
        try:
            factory = (
                ExhaustiveStructuralAnalyser if case.solver == "exhaustive" else scc.CausalizationStructuralAnalyzer
            )
            resources.enter_context(patch.object(implementation_module, "CausalizationStructuralAnalyzer", factory))
            implementation = build_model(
                coupled=case.coupled, depth=case.depth, rectangular=case.rectangular, layout=case.layout
            )
            request = EvaluationRequest(output="x", input_domains={"a": Domain.scalar(), "b": Domain.scalar()})
            resources.enter_context(EvaluationContext())
            return cls(case, implementation, request, resources)
        except BaseException:
            resources.close()
            raise

    def analyse(self) -> None:
        """Time analyser construction, planning and realisation exactly once."""
        if self.closed or self.result is not None:
            msg = "Each benchmark trial must be analysed once in a fresh context."
            raise RuntimeError(msg)
        try:
            self.result = self.implementation.analyser_for(PYTHON_BACKEND).analyse(self.request)
        except BiltAnalysisError as error:
            self.result = error

    def check(self) -> dict[str, object]:
        """Verify every round's answer or rejection outside the timer."""
        result = self.result
        details: dict[str, object]
        if self.case.coupled and self.case.solver == "exhaustive":
            details = check_coupled_rejection(result, solver=self.case.solver, output=self.request.output)
        else:
            if not isinstance(result, BackendCase):
                msg = f"Expected a successful plan, received {result!r}."
                raise AssertionError(msg) from (result if isinstance(result, Exception) else None)
            value = PYTHON_BACKEND.chain_case(result).callable(a=4.0, b=2.0)
            expected = expected_value(coupled=self.case.coupled, depth=self.case.depth, layout=self.case.layout)
            if value != expected:
                msg = f"Expected {expected}, received {value}."
                raise AssertionError(msg)
            details = {"status": "success", "value": value, "expected_value": expected}
        if self.case.rectangular:
            details["structural_shape"] = self._check_rectangular_shape()
        self.checked = True
        return details

    def _check_rectangular_shape(self) -> dict[str, int]:
        incidence = self.implementation.structural_analysis().incidence
        validated = validate_request_structure(incidence, set(self.request.input_domains), self.request.output)
        if validated is None:
            msg = "Rectangular benchmark must have an unknown target."
            raise AssertionError(msg)
        under, well, _ = validated.incidence.partition()
        attributes = validated.incidence.attributes()
        rows = len(validated.snapshot.constraints)
        if rows >= len(attributes) or attributes.index(self.request.output) not in well:
            msg = "Rectangular benchmark must have a well-determined target and surplus unknowns."
            raise AssertionError(msg)
        return {
            "constraints": rows,
            "unknowns": len(attributes),
            "well_determined_unknowns": sum(node < len(attributes) for node in well),
            "underdetermined_unknowns": sum(node < len(attributes) for node in under),
        }

    def close(self) -> None:
        """Restore the solver selection and release the evaluation context."""
        self.resources.close()
        self.closed = True


def check_coupled_rejection(result: object, *, solver: str, output: str) -> dict[str, object]:
    """Reject unrelated failures, including failures wrapped by the analyser.

    SCC reports unsupported coupled execution explicitly. The legacy analyser
    reports only that no acyclic plan exists; require its unwrapped no-route
    error, rather than accepting an exhausted search caused by realisation.
    """
    valid = False
    if solver == "scc" and isinstance(result, BiltExecutionPlanError):
        cause: BaseException = result
        visited: set[int] = set()
        while isinstance(cause, BiltExecutionPlanError) and id(cause) not in visited:
            visited.add(id(cause))
            if cause.__cause__ is None:
                valid = "Execution of coupled blocks is not yet supported" in str(cause)
                break
            cause = cause.__cause__
    elif solver == "exhaustive" and type(result) is BiltAnalysisError:
        valid = (
            str(result).startswith(f"Cannot compute {output} from available inputs ")
            and "route tried was rejected" not in str(result)
            and result.__cause__ is None
        )
    if not valid:
        msg = f"Expected unsupported coupled execution, received {result!r}."
        raise AssertionError(msg) from (result if isinstance(result, Exception) else None)
    return {
        "status": "rejected",
        "error_type": type(result).__name__,
        "message": str(result),
        "rejection_reason": "unsupported_coupled_execution" if solver == "scc" else "no_acyclic_plan",
    }


class SearchWorkBudgetError(Exception):
    """A bounded trial would exceed its structural work budget."""

    def __init__(self, counter: str) -> None:
        """Identify the work counter that reached its limit."""
        self.counter = counter
        super().__init__(counter)


def _counted_operation(
    counts: Counter[str], budgets: dict[str, int | None], name: str, function: Callable[..., object]
) -> Callable[..., object]:
    budget = budgets.get(name)

    @functools.wraps(function)
    def call(*args: object, **kwargs: object) -> object:
        if budget is not None and counts[name] >= budget:
            raise SearchWorkBudgetError(name)
        counts[name] += 1
        return function(*args, **kwargs)

    return call


def _counted_matching[Engine, Result](
    counts: Counter[str], budget: int | None, function: Callable[[Engine, list[tuple[int, int]]], Result | None]
) -> Callable[[Engine, list[tuple[int, int]]], Result | None]:
    label = "execution_matching_calls"

    @functools.wraps(function)
    def call(search: Engine, failed: list[tuple[int, int]]) -> Result | None:
        result = function(search, failed)
        if result is not None:
            if budget is not None and counts[label] >= budget:
                raise SearchWorkBudgetError(label)
            counts[label] += 1
        return result

    return call


def _counted_native_resolution[Result](
    counts: Counter[str],
    function: Callable[..., Result],
    action: Callable[[Result], tuple[str, int, list[int], str] | None],
) -> Callable[..., Result]:
    label = "dependency_resolution_entries"

    @functools.wraps(function)
    def call(engine: NativeTargetSettlement | NativePlanningSession, *args: object, **kwargs: object) -> Result:
        before = engine.resolution_entries()
        result = function(engine, *args, **kwargs)
        counts[label] += engine.resolution_entries() - before
        route = action(result)
        if route is not None and route[0] == "budget_exceeded":
            raise SearchWorkBudgetError(label)
        return result

    return call


def _patch_settlement_counters(stack: ExitStack, counts: Counter[str]) -> None:
    for name in ("start_local_plan", "resume_local_plan"):
        function = getattr(scc_settlement, name)
        stack.enter_context(
            patch.object(scc_settlement, name, _counted_native_resolution(counts, function, lambda result: result[0]))
        )
    stack.enter_context(
        patch.object(
            scc_settlement,
            "next_settlement_action",
            _counted_native_resolution(counts, scc_settlement.next_settlement_action, lambda result: result),
        )
    )


def _counted_expanded_plan(counts: Counter[str]) -> Callable[..., object]:
    expanded_plan = scc_expanded_planning.plan_candidate

    @functools.wraps(expanded_plan)
    def checked_expanded_plan(
        structure: ValidatedStructure, candidate: scc_search.ExpandedPlan, *, allow_nonlinear: bool = False
    ) -> object:
        counts["candidate_checks"] += 1
        if not candidate[2]:
            counts["candidates_without_target_assignment"] += 1
        try:
            return expanded_plan(structure, candidate, allow_nonlinear=allow_nonlinear)
        except BiltAnalysisError:
            counts["planning_rejections"] += 1
            raise

    return checked_expanded_plan


def instrument(
    solver: str, *, matching_budget: int | None = None, resolution_budget: int | None = None
) -> tuple[ExitStack, Counter[str]]:
    """Count search operations and optionally bound SCC matching and resolution work."""
    stack = ExitStack()
    counts: Counter[str] = Counter()
    queries: set[tuple[int, frozenset[str], str]] = set()
    factory = ExhaustiveStructuralAnalyser if solver == "exhaustive" else scc.CausalizationStructuralAnalyzer
    original_required = typing.cast(
        "Callable[[object, set[str], str], frozenset[str] | None]", factory.required_inputs_for_target
    )

    def required(self: object, available: set[str], output: str) -> frozenset[str] | None:
        counts["child_route_queries"] += 1
        key = id(self), frozenset(available), output
        if key not in queries:
            queries.add(key)
            counts["distinct_child_route_queries"] += 1
        return original_required(self, available, output)

    budgets = {"execution_matching_calls": matching_budget, "dependency_resolution_entries": resolution_budget}
    counted = functools.partial(_counted_operation, counts, budgets)

    stack.enter_context(patch.object(factory, "required_inputs_for_target", required))
    if solver == "scc":
        stack.enter_context(scc_settlement.native_resolution_budget(resolution_budget))
        for owner, name, label in (
            (scc_planning, "settled_blocks", "settlement_calls"),
            (scc, "realize_plan", "realisation_attempts"),
            (scc_expanded_search, "realize_qualified_plan", "realisation_attempts"),
            (scc, "validate_request_structure", "structural_validation_calls"),
        ):
            stack.enter_context(patch.object(owner, name, counted(label, getattr(owner, name))))

        _patch_settlement_counters(stack, counts)
        stack.enter_context(
            patch.object(
                scc_search, "next_matching", _counted_matching(counts, matching_budget, scc_search.next_matching)
            )
        )
        stack.enter_context(
            patch.object(
                scc_expanded_search,
                "next_expanded_plan",
                _counted_matching(counts, matching_budget, scc_expanded_search.next_expanded_plan),
            )
        )

        def checked_plan(function: Callable[..., object]) -> Callable[..., object]:
            @functools.wraps(function)
            def plan(assignments: dict[str, object], available: set[str], output: str, **kwargs: object) -> object:
                counts["candidate_checks"] += 1
                if output not in available and output not in assignments:
                    counts["candidates_without_target_assignment"] += 1
                try:
                    return function(assignments, available, output, **kwargs)
                except BiltAnalysisError:
                    counts["planning_rejections"] += 1
                    raise

            return plan

        stack.enter_context(patch.object(scc_planning, "plan_blocks", checked_plan(scc_planning.plan_blocks)))
        stack.enter_context(patch.object(scc_expanded_planning, "plan_candidate", _counted_expanded_plan(counts)))
    else:
        stack.enter_context(
            patch.object(BipartiteGraph, "search", counted("recursive_search_calls", BipartiteGraph.search))
        )
        stack.enter_context(
            patch.object(exhaustive, "realize_plan", counted("realisation_attempts", exhaustive.realize_plan))
        )
    return stack, counts


def count_search(case: SearchCase) -> dict[str, object]:
    """Run instrumentation on a separate fresh trial after timing finishes."""
    trial = SearchTrial.prepare(case)
    try:
        resources, counts = instrument(case.solver)
        with resources:
            trial.analyse()
        details = trial.check()
        details["counts"] = dict(counts)
        return details
    finally:
        trial.close()


if __name__ == "__main__":
    msg = "Run structural benchmarks with: uv run pytest benchmarks --benchmark-only --timeout=100"
    raise SystemExit(msg)
