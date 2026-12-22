"""Shared native candidate enumeration with caller-owned realisation feedback."""

import typing

from bilt._native import NativeCandidateSearch
from bilt.core._structural_analysis._plan import PlanStep

if typing.TYPE_CHECKING:
    import collections.abc

    from bilt.core._model_constituent import BiltModelConstituent
    from bilt.core._structural_analysis._causalization_block_solver._matching import MatchingGraph


type Edge = tuple[int, int]


def next_matching(search: NativeCandidateSearch, failed: list[Edge]) -> list[Edge] | None:
    """Advance the native search; an explicit boundary for benchmark counters."""
    return search.next_candidate(failed)


def _local_rows(graph: MatchingGraph, attributes: dict[str, int]) -> dict[int, tuple[int, list[int]]]:
    rows = {}
    for node in graph.node_indices():
        payload = graph[node]
        if isinstance(payload, str):
            continue
        operation = payload.operation if isinstance(payload, PlanStep) else typing.cast("BiltModelConstituent", payload)
        rows[node] = (id(operation), [attributes[name] for name in operation.__bilt_parameters__ if name in attributes])
    return rows


def candidate_pairs[Step](
    graph: MatchingGraph,
    failures: collections.abc.Collection[Step],
    edge_step: collections.abc.Callable[[MatchingGraph, int, int], Step],
    *,
    output: str | None,
    local: bool,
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
    # The common successful first candidate never needs branch metadata or
    # the original edge list. Construct either only when retrying requires it.
    while True:
        current_failures = set(failures)
        if known_failures != current_failures:
            known_failures = current_failures
            failed = [(a, b) for a, b in graph.edge_list() if edge_step(graph, a, b) in known_failures]
        matching = next_matching(search, failed)
        if matching is None:
            return
        yield matching
        if local:
            search.set_local_rows(_local_rows(graph, attributes))
            local = False
