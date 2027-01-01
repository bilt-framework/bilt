"""Search primitive directions and block formulations within the expanded scope."""

import typing

from bilt.core._errors import BiltAnalysisError
from bilt.core._structural_analysis._causalization_block_solver import _expanded_planning as planning
from bilt.core._structural_analysis._causalization_block_solver._candidate_search import next_expanded_plan
from bilt.core._structural_analysis._causalization_block_solver._errors import BiltExecutionPlanError
from bilt.core._structural_analysis._qualified_block import QualifiedPlan, QualifiedStep
from bilt.core._structural_analysis._realize_qualified import QualifiedRealizationFailure, realize_qualified_plan

if typing.TYPE_CHECKING:
    from bilt._backend import Backend, BackendCase
    from bilt.core._evaluation_request import EvaluationRequest
    from bilt.core._structural_analysis._causalization_block_solver._structural_validation import ValidatedStructure
    from bilt.core._structural_analysis._realize_qualified import QualifiedFailureKey


def analyse_expanded(
    request: EvaluationRequest, structure: ValidatedStructure, backend: Backend, *, allow_nonlinear: bool = False
) -> BackendCase:
    """Retry qualified formulations without altering structural validation or child caches."""
    rejected: list[tuple[int, int]] = []
    session = structure.session
    session.start_expanded_search(request.output)
    block_failures: dict[QualifiedFailureKey, QualifiedRealizationFailure] = {}
    last_error = None
    while candidate := next_expanded_plan(session, rejected):
        try:
            blocks, directions = planning.plan_candidate(structure, candidate, allow_nonlinear=allow_nonlinear)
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
            rejected.append(directions[result.failed])
    message = f"Cannot compute {request.output} from available inputs {sorted(request.input_domains)}."
    if last_error is not None:
        message += f" A qualified execution route was rejected with: {last_error}"
    raise BiltExecutionPlanError(message) from last_error


def required_inputs_expanded(structure: ValidatedStructure, output: str) -> frozenset[str] | None:
    """Discover a primitive route without compiling it or requiring input domains."""
    session = structure.session
    session.start_expanded_search(output)
    while candidate := next_expanded_plan(session, [], inputs_only=True):
        try:
            # Only coupled blocks need a mathematical verdict for this query.
            planning.plan_candidate(structure, candidate)
        except BiltAnalysisError:
            continue
        _, _, _, required = candidate
        return frozenset(required)
    return None
