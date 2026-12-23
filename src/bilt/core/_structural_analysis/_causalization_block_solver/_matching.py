"""Native execution matching and its original-source sidecar."""

__all__ = ["LocalCandidate"]

import typing
from collections.abc import Mapping

if typing.TYPE_CHECKING:
    import collections.abc

    from bilt._native import NativeLocalMatching, NativePlanningSession
    from bilt.core._model_constituent import BiltModelConstituent
    from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import FullIncidenceGraph


class LocalCandidate(Mapping[str, "BiltModelConstituent"]):
    """Selected model row IDs keyed by the native planner's attribute ranks."""

    def __init__(
        self,
        incidence: FullIncidenceGraph,
        matching: NativeLocalMatching,
        *,
        session: NativePlanningSession,
    ) -> None:
        self.incidence = incidence
        self.matching = matching
        self._rows = dict(matching.pairs())
        self.session = session

    def __getitem__(self, name: str) -> BiltModelConstituent:
        return self.incidence.constituent(self._rows[self.incidence.planning_ids[name]])

    def __iter__(self) -> collections.abc.Iterator[str]:
        return (self.incidence.planning_names[rank] for rank in self._rows)

    def __len__(self) -> int:
        return len(self._rows)
