"""Search primitive directions and block formulations within the expanded scope."""

import typing

from bilt.core._errors import BiltAnalysisError
from bilt.core._structural_analysis._causalization_block_solver import _expanded_planning as planning
from bilt.core._structural_analysis._causalization_block_solver._candidate_search import candidate_pairs
from bilt.core._structural_analysis._causalization_block_solver._errors import BiltExecutionPlanError
from bilt.core._structural_analysis._qualified_block import QualifiedPlan, QualifiedStep
from bilt.core._structural_analysis._realize_qualified import QualifiedRealizationFailure, realize_qualified_plan

if typing.TYPE_CHECKING:
    import collections.abc

    from bilt._backend import Backend, BackendCase
    from bilt.core._evaluation_request import EvaluationRequest
    from bilt.core._structural_analysis._causalization_block_solver._matching import MatchingGraph
    from bilt.core._structural_analysis._causalization_block_solver._structural_validation import ValidatedStructure
    from bilt.core._structural_analysis._realize_qualified import QualifiedFailureKey


def candidate_assignments(
    graph: MatchingGraph, failures: set[QualifiedStep], output: str
) -> collections.abc.Iterator[dict[str, QualifiedStep]]:
    """Decode expanded native candidates, allowing every selected direction to branch."""
    for matching in candidate_pairs(graph, failures, planning.matching_step, output=output, local=False):
        yield {step.output: step for a, b in matching for step in (planning.matching_step(graph, a, b),)}


def analyse_expanded(
    request: EvaluationRequest, structure: ValidatedStructure, backend: Backend, *, allow_nonlinear: bool = False
) -> BackendCase:
    """Retry qualified formulations without altering structural validation or child caches."""
    failures: set[QualifiedStep] = set()
    block_failures: dict[QualifiedFailureKey, QualifiedRealizationFailure] = {}
    last_error = None
    for assignments in candidate_assignments(planning.matching_graph(structure), failures, request.output):
        try:
            blocks = planning.plan_blocks(
                assignments, set(request.input_domains), request.output, allow_nonlinear=allow_nonlinear
            )
        except BiltAnalysisError as error:
            if last_error is None:
                last_error = error
            continue
        result = realize_qualified_plan(
            QualifiedPlan(request, blocks), backend, block_failures, allow_nonlinear=allow_nonlinear
        )
        if not isinstance(result, QualifiedRealizationFailure):
            return result
        last_error = result.cause
        if isinstance(result.failed, QualifiedStep):
            failures.add(result.failed)
    message = f"Cannot compute {request.output} from available inputs {sorted(request.input_domains)}."
    if last_error is not None:
        message += f" A qualified execution route was rejected with: {last_error}"
    raise BiltExecutionPlanError(message) from last_error


def required_inputs_expanded(structure: ValidatedStructure, output: str) -> frozenset[str] | None:
    """Discover a primitive route without compiling it or requiring input domains."""
    for assignments in candidate_assignments(planning.matching_graph(structure), set(), output):
        try:
            blocks = planning.plan_blocks(assignments, set(structure.snapshot.available), output)
        except BiltAnalysisError:
            continue
        return planning.required_inputs(blocks)
    return None
