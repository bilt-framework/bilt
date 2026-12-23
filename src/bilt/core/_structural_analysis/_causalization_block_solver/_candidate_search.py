"""Shared native candidate enumeration with caller-owned realisation feedback."""

import typing

from bilt._native import NativeCandidateSearch

if typing.TYPE_CHECKING:
    import collections.abc

    from bilt._native import NativeLocalCandidateSearch
    from bilt.core._structural_analysis._causalization_block_solver._matching import MatchingGraph


type Edge = tuple[int, int]


def next_matching(search: NativeCandidateSearch | NativeLocalCandidateSearch, failed: list[Edge]) -> list[Edge] | None:
    """Advance the native search; an explicit boundary for benchmark counters."""
    return search.next_candidate(failed)


def candidate_pairs[Step](
    graph: MatchingGraph,
    failures: collections.abc.Collection[Step],
    edge_step: collections.abc.Callable[[MatchingGraph, int, int], Step],
    *,
    output: str | None,
) -> collections.abc.Iterator[list[Edge]]:
    attributes = {
        typing.cast("str", graph[node]): node for node in graph.node_indices() if isinstance(graph[node], str)
    }
    target = None if output is None else attributes.get(output)
    if output is not None and target is None:
        return

    search = NativeCandidateSearch(graph.native, target)
    failed: list[Edge] = []
    known_failures: set[Step] = set()
    while True:
        current_failures = set(failures)
        if known_failures != current_failures:
            known_failures = current_failures
            failed = [(a, b) for a, b in graph.edge_list() if edge_step(graph, a, b) in known_failures]
        matching = next_matching(search, failed)
        if matching is None:
            return
        yield matching
