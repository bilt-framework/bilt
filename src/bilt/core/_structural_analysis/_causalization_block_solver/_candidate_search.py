"""Shared native search boundaries for execution work counters."""

import typing

if typing.TYPE_CHECKING:
    from bilt._native import NativeCandidateSearch, NativeLocalCandidateSearch, NativePlanningSession
    from bilt.core._structural_analysis._causalization_block_solver._search import SessionCandidates

type Edge = tuple[int, int]
type ExpandedPlan = tuple[list[tuple[list[tuple[int, int, str]], bool]], str | None, bool]


def next_matching(
    search: NativeCandidateSearch | NativeLocalCandidateSearch | SessionCandidates, failed: list[Edge]
) -> list[Edge] | None:
    return search.next_candidate(failed)


def next_expanded_plan(session: NativePlanningSession, failed: list[Edge]) -> ExpandedPlan | None:
    return session.next_expanded_plan(failed)
