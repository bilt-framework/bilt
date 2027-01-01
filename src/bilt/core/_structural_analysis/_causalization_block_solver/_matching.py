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
        self.session = session

    def __getitem__(self, name: str) -> BiltModelConstituent:
        source = self.matching.source(self.incidence.planning_ids[name])
        if source is None:
            raise KeyError(name)
        return self.incidence.constituent(source)

    def __contains__(self, name: object) -> bool:
        if not isinstance(name, str):
            return False
        rank = self.incidence.planning_ids.get(name)
        return rank is not None and self.matching.source(rank) is not None

    def __iter__(self) -> collections.abc.Iterator[str]:
        return (self.incidence.planning_names[rank] for rank in self.matching.outputs())

    def __len__(self) -> int:
        return len(self.matching)
