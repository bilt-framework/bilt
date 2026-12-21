"""Native incidence ownership, boundary validation and independent scope parity."""

import random
from unittest.mock import PropertyMock, patch

import pytest
from incidence_scope_reference import ReferenceIncidence, Row

from bilt._native import NativeIncidence
from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import FullIncidenceGraph


def test_native_scope_matches_graph_walk_on_generated_incidence() -> None:
    rng = random.Random(764)  # noqa: S311 - deterministic differential test
    for _ in range(400):
        attribute_count, row_count = rng.randrange(1, 30), rng.randrange(30)
        node_count = attribute_count + row_count
        ids = list(range(node_count))
        rng.shuffle(ids)
        attributes = ids[:attribute_count]
        rows: list[Row] = []
        for node in ids[attribute_count:]:
            connected = rng.sample(attributes, rng.randrange(min(attribute_count, 6) + 1))
            child = rng.randrange(4) == 0
            output = rng.choice(connected) if connected and not child and rng.randrange(2) else None
            rows.append((node, connected, output, child))
        graph = NativeIncidence(node_count, attributes, rows)
        reference = ReferenceIncidence(node_count, attributes, rows)
        expected_edges = [(node, attribute) for node, connected, _, _ in rows for attribute in connected]
        assert graph.edges() == expected_edges
        for _ in range(4):
            supplied = rng.sample(attributes, rng.randrange(attribute_count + 1))
            targets = rng.choices(attributes, k=rng.randrange(5))
            assert graph.scope(supplied, targets) == reference.scope(supplied, targets)
        assert graph.edges() == expected_edges


@pytest.mark.parametrize(
    "rows",
    ([(0, [0], None, False)], [(1, [1], None, False)], [(1, [0, 0], None, False)], [(1, [0], 1, False)]),
)
def test_native_incidence_rejects_invalid_row_tables(rows: list[Row]) -> None:
    with pytest.raises(ValueError, match=r"[Ii]ncidence|attribute"):
        NativeIncidence(2, [0], rows)


def test_native_incidence_rejects_row_and_out_of_range_scope_ids() -> None:
    graph = NativeIncidence(2, [0], [(1, [0], None, False)])
    with pytest.raises(ValueError, match="non-attribute"):
        graph.scope([], [1])
    with pytest.raises(ValueError, match="non-attribute"):
        graph.scope([2], [0])


def test_empty_scope_does_not_require_a_matching_graph() -> None:
    with patch.object(FullIncidenceGraph, "graph", new_callable=PropertyMock, side_effect=AssertionError("matching")):
        graph = FullIncidenceGraph([])
        assert graph.scope_nodes(frozenset({"input"}), frozenset({"missing"})) == ([], [], [])
