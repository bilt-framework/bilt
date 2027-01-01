"""Shared native search boundaries for execution work counters."""

import typing

if typing.TYPE_CHECKING:
    from bilt._native import NativeLocalMatching, NativePlanningSession
    from bilt.core._structural_analysis._causalization_block_solver._search import SessionCandidates

type Edge = tuple[int, int]
type ExpandedPlan = tuple[list[tuple[list[tuple[int, int, str]], bool]], str | None, bool, list[str]]


def next_matching(search: SessionCandidates, failed: list[Edge]) -> NativeLocalMatching | None:
    return search.next_candidate(failed)


def next_expanded_plan(
    session: NativePlanningSession, failed: list[Edge], *, inputs_only: bool = False
) -> ExpandedPlan | None:
    return session.next_expanded_plan(failed, inputs_only=inputs_only)
