"""Enumerate matching candidates and prune failed assignment choices."""

__all__ = ["candidate_assignments"]

import typing

from bilt.core._structural_analysis._causalization_block_solver._candidate_search import candidate_pairs
from bilt.core._structural_analysis._causalization_block_solver._matching import LocalCandidate, decode_matching
from bilt.core._structural_analysis._plan import PlanStep

if typing.TYPE_CHECKING:
    import collections.abc

    from bilt.core._model_constituent import BiltModelConstituent
    from bilt.core._structural_analysis._causalization_block_solver._matching import MatchingGraph
    from bilt.core._structural_analysis._realize import RealizationFailure


def _edge_step(graph: MatchingGraph, first: int, second: int) -> PlanStep:
    """Identify the computation represented by a matching edge."""
    if isinstance(graph[first], str):
        attribute_node, constituent_node = first, second
    else:
        constituent_node, attribute_node = first, second

    candidate = graph[constituent_node]
    if isinstance(candidate, PlanStep):
        return candidate

    return PlanStep(
        operation=typing.cast("BiltModelConstituent", candidate),
        output=typing.cast("str", graph[attribute_node]),
    )


def candidate_assignments(
    graph: MatchingGraph,
    failures: collections.abc.Mapping[PlanStep, RealizationFailure],
    *,
    output: str | None,
) -> collections.abc.Iterator[collections.abc.Mapping[str, BiltModelConstituent]]:
    """Carry native candidates forward using the original model row IDs."""
    for matching in candidate_pairs(graph, failures, _edge_step, output=output, local=True):
        incidence = graph.incidence
        if incidence is None:
            yield decode_matching(graph, matching)
        else:
            yield LocalCandidate(incidence, incidence.native.rank_matching(graph.native, matching))
