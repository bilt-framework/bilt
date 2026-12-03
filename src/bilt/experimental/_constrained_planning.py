"""Compare ordinary and conservation-constrained local scalar routes."""

import dataclasses
import math
import statistics
import time
import typing

from bilt._backend._python import PYTHON_BACKEND
from bilt.core._equation import BasicEquation
from bilt.core._evaluation_context import EvaluationContext

from ._conservation_audit import _required
from ._evaluation import lower_scalar_values
from ._invariant_evaluation import assess_polynomial_values
from ._plan_conservation import _inspect_plan, _local_case, _references, _selected_residuals
from ._symbolic_invariants import polynomial_certificate

if typing.TYPE_CHECKING:
    from collections.abc import Mapping
    from fractions import Fraction

    from bilt._backend import Backend, BackendCase
    from bilt.core._structural_analysis._plan import AnalysisPlan
    from bilt.core._system._implementation import Implementation

    from ._evaluation import ValueSource
    from ._invariant_evaluation import PolynomialAssessment
    from ._plan_conservation import PlanConservationReport, _Reference


@dataclasses.dataclass(frozen=True, slots=True)
class ConservationPlanTrial:
    """One realised route and measurements for that exact route."""

    inspection: PlanConservationReport
    values: dict[str, object]
    assessments: tuple[PolynomialAssessment, ...]
    planning_seconds: float
    chaining_seconds: float
    warm_seconds: float

    @property
    def computed_ports(self) -> int:
        return len(self.inspection.plan.steps)

    @property
    def cyclic_blocks(self) -> int:
        return sum(block.is_cyclic for block in self.inspection.plan.blocks)

    @property
    def established(self) -> bool:
        """Require numerical satisfaction and proof, or a fully supplied balance."""
        return bool(self.assessments) and all(
            assessment.status == "satisfied"
            and (check.proof != "not_established" or check.required_ports <= self.inspection.plan.inputs)
            for check, assessment in zip(self.inspection.checks, self.assessments, strict=True)
        )


@dataclasses.dataclass(frozen=True, slots=True)
class DerivedRouteCandidate:
    """Exact row replacement opportunity, not an executable substitute."""

    target: str
    replaced_equation: str
    weights: dict[str, Fraction]
    dependencies: frozenset[str]
    potentially_omitted_ports: frozenset[str]


@dataclasses.dataclass(frozen=True, slots=True)
class ConservationPlanningReport:
    """Compare first accepted and bounded scored routes for one target."""

    output: str
    expanded_targets: tuple[str, ...]
    minimal: ConservationPlanTrial
    expanded: ConservationPlanTrial
    scored: ConservationPlanTrial
    scored_candidates: int
    discovery_seconds: float
    derived_routes: tuple[DerivedRouteCandidate, ...]

    def require_result(self) -> object:
        """Reject unsupported or numerically unsatisfied selected identities."""
        if not self.scored.established:
            message = "Conservation could not be established for the scored plan."
            raise ValueError(message)
        return self.scored.values[self.output]


def _score(report: PlanConservationReport) -> tuple[int, ...]:
    gaps = sum(
        bool(check.missing_ports)
        or (check.proof == "not_established" and not check.required_ports <= report.plan.inputs)
        for check in report.checks
    )
    return gaps, len(report.plan.steps), sum(block.is_cyclic for block in report.plan.blocks)


def _run_trial(  # noqa: PLR0913, PLR0917
    implementation: Implementation,
    inputs: dict[str, object],
    backend: Backend,
    inspection: PlanConservationReport,
    case: BackendCase | None,
    planning_seconds: float,
    *,
    repeats: int,
    rtol: float,
) -> ConservationPlanTrial:
    with EvaluationContext() as evaluation:
        evaluation.domains.bind_all(inputs.values())
        start = time.perf_counter()
        compiled = None if case is None else backend.chain_case(dataclasses.replace(case, expose_intermediates=True))
        chaining_seconds = time.perf_counter() - start
        computed = (
            {} if compiled is None else implementation._execute_exposed_callable(inputs, backend, compiled)  # noqa: SLF001
        )
        times: list[float] = []
        for _ in range(repeats):
            start = time.perf_counter()
            if compiled is not None:
                implementation._execute_exposed_callable(inputs, backend, compiled)  # noqa: SLF001
            times.append(time.perf_counter() - start)
    values = computed | inputs
    sources: dict[str, ValueSource] = dict.fromkeys(values, "computed")
    for port in inputs:
        sources[port] = "input"
    checks = tuple(
        assess_polynomial_values(implementation, check.residual, check.dimension, values, sources, {}, rtol=rtol)
        for check in inspection.checks
    )
    return ConservationPlanTrial(
        inspection, values, checks, planning_seconds, chaining_seconds, statistics.median(times)
    )


def _closure(plan: AnalysisPlan, targets: frozenset[str]) -> frozenset[str]:
    steps = {step.output: step for step in plan.steps}
    pending = list(targets)
    visited: set[str] = set()
    while pending:
        port = pending.pop()
        if port in visited or port in plan.inputs or port not in steps:
            continue
        visited.add(port)
        pending.extend(steps[port].consumed)
    return frozenset(visited)


def _derived_routes(
    implementation: Implementation, report: PlanConservationReport, output: str
) -> tuple[DerivedRouteCandidate, ...]:
    """Identify affine-in-target substitutions with invertible constant row operations.

    Keep all other source equations as obligations. The reported shorter
    dependency closure is only potential: domain restrictions and existence of
    omitted unknowns still need checking. No equation is replaced in execution.
    """
    plan = report.plan
    if any(block.is_cyclic for block in plan.blocks):
        return ()
    step = next((step for step in plan.steps if step.output == output), None)
    if step is None:
        return ()
    original = _closure(plan, frozenset({output}))
    groups = _selected_residuals(implementation, report.selected_equations)
    result: list[DerivedRouteCandidate] = []
    for check in report.checks:
        coefficients = check.residual.coefficients
        if (output,) not in coefficients or any(output in term and term != (output,) for term in coefficients):
            continue
        weights = polynomial_certificate(groups.get(check.dimension, {}), coefficients)
        if not weights or not weights.get(step.operation.__bilt_name__):
            continue
        dependencies = check.required_ports - {output}
        if not dependencies <= report.available_ports:
            continue
        closure = _closure(plan, dependencies)
        if output in closure:
            continue
        omitted = original - closure - {output}
        if omitted:
            result.append(DerivedRouteCandidate(output, step.operation.__bilt_name__, weights, dependencies, omitted))
    return tuple(result)


@dataclasses.dataclass(frozen=True)
class _Comparison:
    implementation: Implementation
    inputs: dict[str, object]
    backend: Backend
    references: tuple[_Reference, ...]
    skipped: dict[str, str]
    repeats: int
    rtol: float

    def inspect(self, plan: AnalysisPlan, targets: tuple[str, ...]) -> PlanConservationReport:
        return _inspect_plan(self.implementation, plan, targets, self.references, self.skipped)

    def run(
        self, plan: AnalysisPlan, case: BackendCase | None, targets: tuple[str, ...], elapsed: float
    ) -> ConservationPlanTrial:
        return _run_trial(
            self.implementation,
            self.inputs,
            self.backend,
            self.inspect(plan, targets),
            case,
            elapsed,
            repeats=self.repeats,
            rtol=self.rtol,
        )


def compare_conservation_plans(  # noqa: PLR0913
    implementation: Implementation,
    inputs: Mapping[str, object],
    output: str,
    *,
    backend: Backend = PYTHON_BACKEND,
    repeats: int = 5,
    rtol: float = 1e-9,
) -> ConservationPlanningReport:
    """Compare fresh ordinary, expanded and scored local scalar equation plans.

    The selected identity scope is fixed by the ordinary route before expanding
    targets. Score realised maximum-cardinality matching candidates first by
    missing coverage/proof, then by number of steps and cyclic blocks. The
    existing 24-candidate search budget is not an optimality guarantee.

    No changes to ordinary planning or original equations. No separate-route
    fallback. Measurements are fresh planning, callable chaining, and median
    repeated execution after one warm-up, not end-to-end application timings.
    Only direct equations are accepted, to avoid repeated side-effecting
    transforms or uninspected child routes. require_result checks the selected
    identities only; it is not a claim of whole-model physical validity.
    """
    if repeats < 1 or not math.isfinite(rtol) or rtol < 0:
        message = "Repeats must be positive and tolerance finite and nonnegative."
        raise ValueError(message)
    if any(
        not isinstance(component, BasicEquation) or component.__bilt_sub_systems__
        for component in implementation._components.values()  # noqa: SLF001
    ):
        message = "Constrained comparison supports direct scalar equations only."
        raise ValueError(message)
    supplied = dict(inputs)
    lower_scalar_values(implementation, "constrained planning", supplied)
    start = time.perf_counter()
    ordinary, ordinary_case = _local_case(implementation, supplied.keys(), (output,), backend)
    ordinary_time = time.perf_counter() - start
    start = time.perf_counter()
    references, skipped = _references(implementation)
    focus = {output} | {step.output for step in ordinary.steps}
    selected = tuple(reference for reference in references if _required(reference.residual) & focus)
    required = {port for reference in selected for port in _required(reference.residual)}
    targets = (output, *sorted(required - supplied.keys() - {output}))
    discovery_seconds = time.perf_counter() - start
    comparison = _Comparison(implementation, supplied, backend, selected, skipped, repeats, rtol)
    minimal = comparison.run(ordinary, ordinary_case, (output,), ordinary_time)
    start = time.perf_counter()
    expanded, expanded_case = _local_case(implementation, supplied.keys(), targets, backend)
    expanded_time = time.perf_counter() - start
    first = comparison.run(expanded, expanded_case, targets, expanded_time)
    scores: list[tuple[int, ...]] = []

    def score(case: BackendCase) -> tuple[int, ...]:
        if case.analysis_plan is None:
            message = "Scored comparison requires a retained local analysis plan."
            raise ValueError(message)
        value = _score(comparison.inspect(case.analysis_plan, targets))
        scores.append(value)
        return value

    start = time.perf_counter()
    scored, scored_case = _local_case(implementation, supplied.keys(), targets, backend, score=score)
    scored_time = time.perf_counter() - start
    best = comparison.run(scored, scored_case, targets, scored_time)
    return ConservationPlanningReport(
        output,
        targets,
        minimal,
        first,
        best,
        len(scores),
        discovery_seconds,
        _derived_routes(implementation, best.inspection, output),
    )
