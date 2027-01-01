"""Cross-language structural classification; pure graph cases live in Rust."""

import pytest
import rustworkx as rx

from bilt.core._structural_analysis._causalization_block_solver._dm import dulmage_mendelsohn


def test_partition_rejects_edges_within_one_side() -> None:
    graph = rx.PyGraph(multigraph=False)
    x, y = graph.add_nodes_from(("x", "y"))
    graph.add_edge(x, y, None)

    with pytest.raises(ValueError, match="connect an attribute"):
        dulmage_mendelsohn(graph, {x, y})


def test_partition_rejects_unknown_attribute_nodes() -> None:
    graph = rx.PyGraph(multigraph=False)
    removed = graph.add_node("removed")
    graph.remove_node(removed)

    with pytest.raises(ValueError, match="belong to the graph"):
        dulmage_mendelsohn(graph, {removed})
