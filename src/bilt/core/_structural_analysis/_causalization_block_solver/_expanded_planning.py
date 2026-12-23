"""Plan the primitive scope when a coupled block crosses implementation paths."""

import typing

from bilt.core._equation import BasicEquation
from bilt.core._structural_analysis._block_classification import classify_coupled_block
from bilt.core._structural_analysis._causalization_block_solver._dependency_planning import dependency_blocks
from bilt.core._structural_analysis._causalization_block_solver._errors import BiltExecutionPlanError
from bilt.core._structural_analysis._causalization_block_solver._matching import MatchingGraph, Payload
from bilt.core._structural_analysis._linear_block import BiltLinearBlockError
from bilt.core._structural_analysis._qualified_block import QualifiedBlock, QualifiedEquation, QualifiedStep

if typing.TYPE_CHECKING:
    import collections.abc

    from bilt.core._structural_analysis._causalization_block_solver._candidate_search import ExpandedPlan
    from bilt.core._structural_analysis._causalization_block_solver._structural_validation import ValidatedStructure


def matching_graph(structure: ValidatedStructure) -> MatchingGraph:
    """Build execution candidates lazily from the native well-determined region."""
    native, attributes = structure.incidence.matching_graph()
    payloads: list[Payload] = [*attributes, *structure.well_constraints]
    return MatchingGraph(native, dict(enumerate(payloads)))


def plan_candidate(
    structure: ValidatedStructure, candidate: ExpandedPlan, *, allow_nonlinear: bool = False
) -> tuple[tuple[QualifiedStep | QualifiedBlock, ...], dict[QualifiedStep, tuple[int, int]]]:
    """Decode and classify the ordered target closure returned by the session."""
    blocks, missing, _ = candidate
    if missing is not None:
        message = f"No expanded primitive producer for {missing!r}."
        raise BiltExecutionPlanError(message)

    offsets = list(dict.fromkeys(row for block, _ in blocks for _, row, _ in block))
    constraints = dict(zip(offsets, structure.expansion.constraints(offsets), strict=True))
    directions: dict[QualifiedStep, tuple[int, int]] = {}
    ordered = []
    for block, cyclic in blocks:
        steps = []
        for attribute, row, output in block:
            constraint = constraints[row]
            step = QualifiedStep(constraint.operation, constraint.path, output)
            directions[step] = (attribute, row)
            steps.append(step)
        ordered.append(_make_block(tuple(steps), cyclic=cyclic, allow_nonlinear=allow_nonlinear))
    return tuple(ordered), directions


def plan_blocks(
    assignments: collections.abc.Mapping[str, QualifiedStep],
    available: set[str],
    output: str,
    *,
    allow_nonlinear: bool = False,
) -> tuple[QualifiedStep | QualifiedBlock, ...]:
    """Select the target closure and retain ordered supported coupled equation SCCs."""
    result = dependency_blocks(assignments, available, (output,), lambda step: step.inputs)
    if isinstance(result, str):
        message = f"No expanded primitive producer for {result!r}."
        raise BiltExecutionPlanError(message)
    return tuple(_make_block(steps, cyclic=cyclic, allow_nonlinear=allow_nonlinear) for steps, cyclic in result)


def _make_block(
    steps: tuple[QualifiedStep, ...],
    *,
    cyclic: bool,
    allow_nonlinear: bool = False,
) -> QualifiedStep | QualifiedBlock:
    if not cyclic:
        return steps[0]
    if not all(isinstance(step.source, BasicEquation) for step in steps):
        message = "Execution of coupled blocks is not yet supported for qualified transform feedback."
        raise BiltExecutionPlanError(message)
    block = QualifiedBlock(
        tuple(QualifiedEquation(typing.cast("BasicEquation", step.source), step.path) for step in steps),
        tuple(step.output for step in steps),
    )
    try:
        classify_coupled_block(block, allow_nonlinear=allow_nonlinear)
    except BiltLinearBlockError as error:
        message = f"Execution of coupled blocks is not yet supported for this qualified formulation: {error}"
        raise BiltExecutionPlanError(message) from error
    return block


def required_inputs(blocks: tuple[QualifiedStep | QualifiedBlock, ...]) -> frozenset[str]:
    produced = {
        name for block in blocks for name in (block.unknowns if isinstance(block, QualifiedBlock) else (block.output,))
    }
    return frozenset(name for block in blocks for name in block.inputs if name not in produced)
