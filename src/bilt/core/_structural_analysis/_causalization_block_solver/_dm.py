"""Translate native structural classifications to caller-owned node IDs."""

__all__ = ["DMPartition", "dulmage_mendelsohn", "partition_ids"]

import dataclasses
import typing

from bilt._native import decompose_incidence

if typing.TYPE_CHECKING:
    import collections.abc

    import rustworkx as rx


@dataclasses.dataclass(frozen=True)
class DMPartition:
    """Coarse structural regions, not numerical consistency or solvability."""

    underdetermined: frozenset[int]
    well_determined: frozenset[int]
    overdetermined: frozenset[int]


def partition_ids(
    nodes: list[int],
    attributes: list[int],
    edges: list[tuple[int, int]],
    supplied: list[int],
) -> DMPartition:
    under, well, over = decompose_incidence(nodes, attributes, edges, supplied)
    return DMPartition(frozenset(under), frozenset(well), frozenset(over))


def dulmage_mendelsohn(
    graph: rx.PyGraph,
    attribute_nodes: collections.abc.Set[int],
    *,
    supplied: collections.abc.Iterable[int] = (),
) -> DMPartition:
    """Adapt an existing incidence view without mutating or copying it."""
    return partition_ids(list(graph.node_indices()), list(attribute_nodes), list(graph.edge_list()), list(supplied))
