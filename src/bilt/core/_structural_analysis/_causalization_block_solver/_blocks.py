"""Condense and order dependency graphs for both local and expanded planning."""

__all__ = ["ordered_blocks", "ordered_scc_blocks"]

import typing

import rustworkx as rx

from bilt.core._structural_analysis._plan import PlanBlock

if typing.TYPE_CHECKING:
    from collections.abc import Callable

    from bilt.core._structural_analysis._plan import PlanStep


class _OutputStep(typing.Protocol):
    @property
    def output(self) -> str: ...


def ordered_scc_blocks[Step: _OutputStep, Block](
    dependency_graph: rx.PyDiGraph,
    make_block: Callable[[tuple[Step, ...], bool], Block],
) -> tuple[Block, ...]:
    """Group strongly connected steps and order producers before consumers.

    The caller supplies the block representation. Steps within a component
    are sorted by output for reproducibility, not for execution.
    """
    block_graph = rx.PyDiGraph(multigraph=False)
    node_to_block: dict[int, int] = {}

    for component in rx.strongly_connected_components(dependency_graph):
        steps = tuple(
            sorted(
                (typing.cast("Step", dependency_graph[node]) for node in component),
                key=lambda step: step.output,
            )
        )
        cyclic = len(component) > 1 or dependency_graph.has_edge(component[0], component[0])
        block_node = block_graph.add_node((steps[0].output, make_block(steps, cyclic)))
        node_to_block.update(dict.fromkeys(component, block_node))

    for source, target in dependency_graph.edge_list():
        source_block = node_to_block[source]
        target_block = node_to_block[target]
        if source_block != target_block:
            block_graph.add_edge(source_block, target_block, None)

    return tuple(item[1] for item in rx.lexicographical_topological_sort(block_graph, lambda item: item[0]))


def ordered_blocks(dependency_graph: rx.PyDiGraph) -> tuple[PlanBlock, ...]:
    """Construct local plan blocks in dependency order."""

    def make_block(steps: tuple[PlanStep, ...], cyclic: bool) -> PlanBlock:  # noqa: FBT001 - SCC factory callback
        return PlanBlock(steps=steps, is_cyclic=cyclic)

    return ordered_scc_blocks(dependency_graph, make_block)
