"""Enumerate local matching candidates and pass model IDs across the native boundary."""

__all__ = ["candidate_assignments", "start_local_search"]

import typing
from dataclasses import dataclass

from bilt.core._structural_analysis._causalization_block_solver import _candidate_search
from bilt.core._structural_analysis._causalization_block_solver._matching import LocalCandidate

if typing.TYPE_CHECKING:
    import collections.abc

    from bilt._native import (
        NativeForwardProducers,
        NativeLocalCandidateSearch,
        NativePlanningSession,
        NativeStructuralExpansion,
    )
    from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import FullIncidenceGraph
    from bilt.core._structural_analysis._plan import PlanStep
    from bilt.core._structural_analysis._realize import RealizationFailure

type MatchingPreferences = tuple[NativeStructuralExpansion, NativeForwardProducers]


@dataclass(frozen=True, slots=True)
class SessionCandidates:
    session: NativePlanningSession
    preferred: bool

    def next_candidate(self, rejected: list[tuple[int, int]]) -> list[tuple[int, int]] | None:
        return self.session.next_local_candidate(self.preferred, rejected)


def start_local_search(
    incidence: FullIncidenceGraph,
    available: collections.abc.Set[str],
    output: str | None,
    preferences: MatchingPreferences | SessionCandidates | None = None,
) -> NativeLocalCandidateSearch | SessionCandidates | None:
    ranks = incidence.planning_ids
    target = None
    if output is not None and output not in available:
        target = ranks.get(output)
        if target is None:
            return None
    if isinstance(preferences, SessionCandidates):
        preferences.session.start_local_search(target, preferences.preferred)
        return preferences
    return incidence.native.local_candidate_search(
        [ranks[name] for name in available if name in ranks],
        target,
        preferences,
    )


def candidate_assignments(
    incidence: FullIncidenceGraph,
    session: NativeLocalCandidateSearch | SessionCandidates | None,
    failures: collections.abc.Mapping[PlanStep, RealizationFailure],
) -> collections.abc.Iterator[LocalCandidate]:
    """Realisation failures use canonical source IDs; candidates use original rows."""
    if session is None:
        return
    rejected: list[tuple[int, int]] = []
    known_failures: set[PlanStep] = set()
    while True:
        current_failures = set(failures)
        if known_failures != current_failures:
            known_failures = current_failures
            rejected = []
            for step in known_failures:
                source = incidence.source_id(step.operation)
                output = incidence.planning_ids.get(step.output)
                if source is not None and output is not None:
                    rejected.append((source, output))
        matching = _candidate_search.next_matching(session, rejected)
        if matching is None:
            return
        if isinstance(session, SessionCandidates):
            yield LocalCandidate(incidence, matching, session=session.session, preferred=session.preferred)
        else:
            yield LocalCandidate(incidence, matching)
