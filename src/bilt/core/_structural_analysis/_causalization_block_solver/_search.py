"""Enumerate matching candidates and prune failed assignment choices."""

__all__ = ["candidate_assignments"]

import typing

from bilt.core._structural_analysis._causalization_block_solver._candidate_search import candidate_pairs
from bilt.core._structural_analysis._causalization_block_solver._matching import decode_matching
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
) -> collections.abc.Iterator[dict[str, BiltModelConstituent]]:
    """Decode local target-pruned native candidates into their original operations."""
    for matching in candidate_pairs(graph, failures, _edge_step, output=output, local=True):
        yield decode_matching(graph, matching)
