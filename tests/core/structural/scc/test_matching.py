"""The native matcher retains route choices and original Python source identities."""

import random
from typing import TYPE_CHECKING

from candidate_matching_reference import reference_matching, reference_matching_graph

if TYPE_CHECKING:
    from incidence_scope_reference import Row

from bilt import Implementation, Interface, equation, field, system, transform
from bilt._native import NativeIncidence, NativePlanningSession
from bilt.core._structural_analysis._causalization_block_solver import _search as search
from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import FullIncidenceGraph
from bilt.core._sub_system import SubSystemConstituent


def test_native_candidates_match_legacy_weighted_routes_and_retries() -> None:
    rng = random.Random(766)  # noqa: S311 - deterministic differential test
    for _ in range(300):
        attribute_count, row_count = rng.randrange(1, 20), rng.randrange(1, 20)
        ids = list(range(attribute_count + row_count))
        rng.shuffle(ids)
        attributes = ids[:attribute_count]
        rows: list[Row] = []
        self_reading = []
        for node in ids[attribute_count:]:
            connected = rng.sample(attributes, rng.randrange(min(attribute_count, 5) + 1))
            child = rng.randrange(4) == 0
            output = rng.choice(connected) if connected and not child and rng.randrange(2) else None
            rows.append((node, connected, output, child))
            if output is not None and rng.randrange(4) == 0:
                self_reading.append(node)
        topology = NativeIncidence(len(ids), attributes, rows)
        supplied = rng.sample(attributes, rng.randrange(attribute_count + 1))
        native = topology.matching_graph(supplied, self_reading)
        legacy = reference_matching_graph(len(ids), rows, supplied, self_reading)
        assert native.payloads() == [(node, *legacy[node]) for node in legacy.node_indices()]
        assert native.weighted_edges() == list(legacy.weighted_edge_list())
        for _ in range(4):
            assert {(min(a, b), max(a, b)) for a, b in native.matching()} == reference_matching(legacy)
            edges = native.edges()
            if not edges:
                break
            edge = rng.choice(edges)
            native = native.copy()
            native.remove_edges([edge])
            legacy.remove_edge(*edge)


def test_matching_preserves_child_and_parent_source_identity() -> None:
    @system
    class Child(metaclass=Interface):
        a: float = field()
        b: float = field()
        c: float = field()

    @transform
    def b(a: float) -> float:
        return a * 2

    @transform
    def c(a: float) -> float:
        return a + 1

    child = SubSystemConstituent("child", Implementation(Child, [b, c]))

    @equation
    def supply(source: float, child: Child) -> bool:
        return child.a == source

    incidence = FullIncidenceGraph([child, supply])

    def assignments_for(available: set[str]) -> dict[str, object]:
        planning = NativePlanningSession(incidence.native, list(available))
        session = search.start_local_search(
            incidence, available, None, search.SessionCandidates(planning, preferred=False)
        )
        return dict(next(search.candidate_assignments(incidence, session, {})))

    assignments = assignments_for({"source"})
    assert assignments == {"child.a": supply, "child.b": child, "child.c": child}
    assert assignments_for({"child.a", "child.b"})["child.c"] is child
