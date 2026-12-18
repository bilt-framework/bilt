"""Plan the primitive scope when a coupled block crosses implementation paths."""

import typing

import rustworkx as rx

from bilt.core._equation import BasicEquation
from bilt.core._structural_analysis._block_classification import classify_coupled_block
from bilt.core._structural_analysis._causalization_block_solver._blocks import ordered_scc_blocks
from bilt.core._structural_analysis._causalization_block_solver._errors import BiltExecutionPlanError
from bilt.core._structural_analysis._linear_block import BiltLinearBlockError
from bilt.core._structural_analysis._qualified_block import QualifiedBlock, QualifiedEquation, QualifiedStep
from bilt.core._transform import BasicTransform

if typing.TYPE_CHECKING:
    import collections.abc

    from bilt.core._structural_analysis._causalization_block_solver._expand_structure import (
        ExpandedConstraint,
        ExpansionSnapshot,
    )


def matching_graph(structure: ExpansionSnapshot) -> rx.PyGraph:
    """Use primitive rows, retaining transform direction and source identity."""
    graph = rx.PyGraph(multigraph=False)
    unknowns = structure.attributes - structure.available
    attributes = {name: graph.add_node(name) for name in sorted(unknowns)}
    for constraint in structure.constraints:
        row = graph.add_node(constraint)
        prefix = ".".join((*constraint.path, "")) if constraint.path else ""
        candidates = (
            {prefix + constraint.operation.__bilt_name__}
            if isinstance(constraint.operation, BasicTransform)
            else constraint.attributes
        )
        for name in sorted(candidates & unknowns):
            graph.add_edge(row, attributes[name], None)
    return graph


def matching_step(graph: rx.PyGraph, first: int, second: int) -> QualifiedStep:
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
    selected = {}
    pending = [output]
    while pending:
        name = pending.pop()
        if name in available or name in selected:
            continue
        if name not in assignments:
            message = f"No expanded primitive producer for {name!r}."
            raise BiltExecutionPlanError(message)
        step = assignments[name]
        selected[name] = step
        pending.extend(step.inputs)
    graph = rx.PyDiGraph(multigraph=False)
    nodes = {name: graph.add_node(step) for name, step in sorted(selected.items())}
    for name, step in selected.items():
        for dependency in step.inputs - available:
            graph.add_edge(nodes[dependency], nodes[name], None)

    def make_block(steps: tuple[QualifiedStep, ...], cyclic: bool) -> QualifiedStep | QualifiedBlock:  # noqa: FBT001
        return _make_block(steps, cyclic=cyclic, allow_nonlinear=allow_nonlinear)

    return ordered_scc_blocks(graph, make_block)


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
