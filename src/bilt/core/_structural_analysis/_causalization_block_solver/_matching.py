"""Native execution matching and its original-source sidecar."""

__all__ = ["MatchingGraph", "build_matching_graph", "find_matching", "prefer_producers"]

import typing
from collections.abc import Mapping

from bilt._native import NativeMatchingGraph
from bilt.core._structural_analysis._plan import PlanStep

if typing.TYPE_CHECKING:
    import collections.abc

    from bilt.core._model_constituent import BiltModelConstituent
    from bilt.core._structural_analysis._causalization_block_solver._expand_structure import ExpandedConstraint
    from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import FullIncidenceGraph

type Payload = str | BiltModelConstituent | PlanStep | ExpandedConstraint


class LocalCandidate(Mapping[str, "BiltModelConstituent"]):
    """Selected model row IDs keyed by the native planner's attribute ranks."""

    def __init__(self, incidence: FullIncidenceGraph, pairs: list[tuple[int, int]]) -> None:
        self.incidence = incidence
        self._rows = dict(pairs)

    def __getitem__(self, name: str) -> BiltModelConstituent:
        return self.incidence.constituent(self._rows[self.incidence.planning_ids[name]])

    def __iter__(self) -> collections.abc.Iterator[str]:
        return (self.incidence.planning_names[rank] for rank in self._rows)

    def __len__(self) -> int:
        return len(self._rows)

    def pairs(self) -> list[tuple[int, int]]:
        return list(self._rows.items())


class MatchingGraph:
    """Request-local Rust candidate topology; immutable Python source lookup."""

    def __init__(
        self,
        native: NativeMatchingGraph,
        payloads: dict[int, Payload],
        incidence: FullIncidenceGraph | None = None,
    ) -> None:
        self.native = native
        self._payloads = payloads
        self.incidence = incidence

    @classmethod
    def from_table(cls, payloads: list[Payload], edges: list[tuple[int, int, int]]) -> MatchingGraph:
        return cls(NativeMatchingGraph(len(payloads), edges), dict(enumerate(payloads)))

    def __getitem__(self, node: int) -> Payload:
        return self._payloads[node]

    def node_indices(self) -> collections.abc.KeysView[int]:
        return self._payloads.keys()

    def edge_list(self) -> list[tuple[int, int]]:
        return self.native.edges()

    def weighted_edge_list(self) -> list[tuple[int, int, int]]:
        return self.native.weighted_edges()

    def neighbors(self, node: int) -> list[int]:
        return self.native.neighbors(node)

    def degree(self, node: int) -> int:
        return self.native.degree(node)

    def copy(self) -> MatchingGraph:
        return MatchingGraph(self.native.copy(), self._payloads, self.incidence)

    def remove_edge(self, first: int, second: int) -> None:
        self.native.remove_edges([(first, second)])

    def remove_edges(self, edges: list[tuple[int, int]]) -> None:
        self.native.remove_edges(edges)

    def matching(self) -> list[tuple[int, int]]:
        return self.native.matching()


def build_matching_graph(
    incidence: FullIncidenceGraph,
    available: collections.abc.Set[str],
) -> MatchingGraph:
    """Build a weighted local candidate graph from the existing native owner."""
    native = incidence.native.matching_graph(
        [incidence.attribute_nodes[name] for name in available if name in incidence.attribute_nodes],
        incidence.self_reading_transforms,
    )
    payloads: dict[int, Payload] = {}
    for node, source, output in native.payloads():
        payloads[node] = (
            incidence.payload(source)
            if output is None
            else PlanStep(operation=incidence.constituent(source), output=incidence.attribute(output))
        )
    return MatchingGraph(native, payloads, incidence)


def prefer_producers(graph: MatchingGraph, producers: dict[str, ExpandedConstraint]) -> None:
    """Boost preferred source identities without removing alternative candidates."""
    preferred_edges = []
    for first, second in graph.edge_list():
        attribute, operation = (first, second) if isinstance(graph[first], str) else (second, first)
        source = producers.get(typing.cast("str", graph[attribute]))
        if source is None:
            continue
        candidate = graph[operation]
        if isinstance(candidate, PlanStep):
            preferred = bool(source.path) and source.path[0] == candidate.operation.__bilt_name__
        else:
            preferred = not source.path and source.operation is candidate
        if preferred:
            preferred_edges.append((first, second))
    graph.native.prefer_edges(preferred_edges)


def find_matching(graph: MatchingGraph) -> dict[str, BiltModelConstituent]:
    """Decode the native maximum-cardinality, maximum-weight assignment."""
    return decode_matching(graph, graph.matching())


def decode_matching(graph: MatchingGraph, pairs: list[tuple[int, int]]) -> dict[str, BiltModelConstituent]:
    """Map a native candidate to original operations without constructing plan steps."""
    assignments: dict[str, BiltModelConstituent] = {}
    for first, second in pairs:
        attribute, operation = (first, second) if isinstance(graph[first], str) else (second, first)
        candidate = graph[operation]
        assignments[typing.cast("str", graph[attribute])] = (
            candidate.operation if isinstance(candidate, PlanStep) else typing.cast("BiltModelConstituent", candidate)
        )
    return assignments
