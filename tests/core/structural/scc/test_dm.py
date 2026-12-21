"""Cross-language structural classification; pure graph cases live in Rust."""

import random

import pytest
import rustworkx as rx
from dm_reference import reference_partition

from bilt.core._structural_analysis._causalization_block_solver._dm import DMPartition, dulmage_mendelsohn


def test_partition_matches_previous_graph_algorithm() -> None:
    rng = random.Random(765)  # noqa: S311 - deterministic differential test
    for _ in range(500):
        graph = rx.PyGraph(multigraph=False)
        attribute_count, row_count = rng.randrange(25), rng.randrange(25)
        nodes = list(graph.add_nodes_from(range(attribute_count + row_count + 3)))
        rng.shuffle(nodes)
        attributes = set(nodes[:attribute_count])
        rows = nodes[attribute_count : attribute_count + row_count]
        for row in rows:
            for attribute in rng.sample(sorted(attributes), rng.randrange(min(attribute_count, 7) + 1)):
                graph.add_edge(row, attribute, None)
        # Exercise sparse IDs after removal and supplied-input reduction.
        graph.remove_nodes_from(nodes[attribute_count + row_count :])
        supplied = set(rng.sample(sorted(attributes), rng.randrange(attribute_count + 1)))
        original_nodes, original_edges = list(graph.node_indices()), list(graph.edge_list())
        reduced = graph.copy()
        reduced.remove_nodes_from(list(supplied))
        expected = DMPartition(*reference_partition(reduced, attributes - supplied))
        assert dulmage_mendelsohn(graph, attributes, supplied=supplied) == expected
        assert list(graph.node_indices()) == original_nodes
        assert list(graph.edge_list()) == original_edges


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
