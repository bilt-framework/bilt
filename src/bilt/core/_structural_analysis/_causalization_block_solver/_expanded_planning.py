"""Plan the primitive scope when a coupled block crosses implementation paths."""

import typing

from bilt.core._equation import BasicEquation
from bilt.core._structural_analysis._block_classification import classify_coupled_block
from bilt.core._structural_analysis._causalization_block_solver._dependency_planning import dependency_blocks
from bilt.core._structural_analysis._causalization_block_solver._errors import BiltExecutionPlanError
from bilt.core._structural_analysis._causalization_block_solver._matching import MatchingGraph, Payload
from bilt.core._structural_analysis._linear_block import BiltLinearBlockError
from bilt.core._structural_analysis._qualified_block import QualifiedBlock, QualifiedEquation, QualifiedStep
from bilt.core._transform import BasicTransform

if typing.TYPE_CHECKING:
    import collections.abc

    from bilt.core._structural_analysis._causalization_block_solver._expand_structure import (
        ExpandedConstraint,
        ExpansionSnapshot,
    )


def matching_graph(structure: ExpansionSnapshot) -> MatchingGraph:
    """Use primitive rows, retaining transform direction and source identity."""
    unknowns = structure.attributes - structure.available
    attributes = {name: index for index, name in enumerate(sorted(unknowns))}
    payloads: list[Payload] = [*attributes, *structure.constraints]
    edges = []
    for row, constraint in enumerate(structure.constraints, start=len(attributes)):
        prefix = ".".join((*constraint.path, "")) if constraint.path else ""
        candidates = (
            {prefix + constraint.operation.__bilt_name__}
            if isinstance(constraint.operation, BasicTransform)
            else constraint.attributes
        )
        # The previous unweighted rustworkx wrapper used default_weight=1.
        edges.extend((row, attributes[name], 1) for name in sorted(candidates & unknowns))
    return MatchingGraph.from_table(payloads, edges)


def matching_step(graph: MatchingGraph, first: int, second: int) -> QualifiedStep:
    attribute, row = (first, second) if isinstance(graph[first], str) else (second, first)
    constraint = typing.cast("ExpandedConstraint", graph[row])
    return QualifiedStep(constraint.operation, constraint.path, typing.cast("str", graph[attribute]))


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
