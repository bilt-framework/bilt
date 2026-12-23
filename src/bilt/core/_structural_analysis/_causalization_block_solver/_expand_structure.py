"""Expand relevant subsystem structure without selecting execution routes."""

__all__ = ["ExpansionSnapshot", "StructuralExpansion"]

import dataclasses
import typing

from bilt._native import NativeStructuralExpansion
from bilt.core._errors import BiltAnalysisError
from bilt.core._structural_analysis._causalization_block_solver._structural_cache import get_structural_cache
from bilt.core._structural_analysis._causalization_block_solver._structural_scope import StructuralBoundary

if typing.TYPE_CHECKING:
    import collections.abc

    from bilt._native import NativeExpandedIncidence, NativeForwardProducers, NativeMatchingGraph, NativePlanningSession
    from bilt.core._equation import BasicEquation
    from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import FullIncidenceGraph
    from bilt.core._sub_system import SubSystemConstituent
    from bilt.core._transform import BasicTransform


@dataclasses.dataclass(frozen=True)
class ExpandedConstraint:
    """An original primitive constraint qualified by its subsystem instance path."""

    path: tuple[str, ...]
    operation: BasicEquation | BasicTransform
    attributes: frozenset[str]

    @property
    def label(self) -> str:
        """Return the qualified source name for diagnostics."""
        return _prefix(self.path) + self.operation.__bilt_name__


@dataclasses.dataclass(frozen=True)
class UnresolvedBoundary:
    """A child instance that has been encountered but not structurally inspected.

    Ports in boundary.required are touched unknowns, not promised outputs.
    The path distinguishes instances that share one implementation.
    """

    path: tuple[str, ...]
    boundary: StructuralBoundary


@dataclasses.dataclass(frozen=True)
class ExpansionSnapshot:
    """Known primitives and explicit uncertainty; this is not a DM classification."""

    constraints: tuple[ExpandedConstraint, ...]
    attributes: frozenset[str]
    available: frozenset[str]
    unresolved: tuple[UnresolvedBoundary, ...]
    expanded_paths: frozenset[tuple[str, ...]]
    query_count: int

    @property
    def complete(self) -> bool:
        """Whether every boundary encountered in this request scope is expanded."""
        return not self.unresolved


class StructuralExpansion:
    """Resume structural discovery by explicitly selecting unresolved child paths.

    Each action drains local and already-open ancestor queries to a fixed point.
    Newly encountered children stay opaque until expand() is called for them.
    This state is request-local and never consults matching or execution failures.
    """

    def __init__(
        self,
        incidence: FullIncidenceGraph,
        available: collections.abc.Set[str],
        output: str,
        *,
        session: NativePlanningSession | None = None,
    ) -> None:
        self.contexts: dict[tuple[str, ...], FullIncidenceGraph] = {(): incidence}
        self._resolved: dict[int, ExpandedConstraint] = {}
        self.available = frozenset(available)
        self._session = session
        self._native = (
            NativeStructuralExpansion(incidence.native, sorted(self.available), output)
            if session is None
            else session.start_scope(output)
        )
        self._next_child = self._native.advance(get_structural_cache())

    def snapshot(self, *, resolved: dict[int, ExpandedConstraint] | None = None) -> ExpansionSnapshot:
        """Capture discovered constraints and unresolved boundaries, reusing resolved rows."""
        attributes, available, rows, boundaries, expanded_paths, query_count = self._native.snapshot()
        constraints = (
            tuple(self._constraint(*row) for row in rows)
            if resolved is None
            else tuple(
                resolved[index] if index in resolved else self._constraint(*row) for index, row in enumerate(rows)
            )
        )
        return ExpansionSnapshot(
            constraints=constraints,
            attributes=frozenset(attributes),
            available=frozenset(available),
            expanded_paths=frozenset(map(tuple, expanded_paths)),
            query_count=query_count,
            unresolved=tuple(
                UnresolvedBoundary(
                    tuple(path),
                    StructuralBoundary(
                        operation=typing.cast(
                            "SubSystemConstituent", self.contexts[tuple(path[:-1])].constituent(source_id)
                        ),
                        available=frozenset(available),
                        required=frozenset(required),
                    ),
                )
                for path, source_id, available, required in boundaries
            ),
        )

    def constraints(self, offsets: list[int]) -> tuple[ExpandedConstraint, ...]:
        """Resolve selected native source rows in the requested order."""
        missing = list(dict.fromkeys(offset for offset in offsets if offset not in self._resolved))
        if missing:
            rows = self._native.rows(missing)
            self._resolved.update((offset, self._constraint(*row)) for offset, row in zip(missing, rows, strict=True))
        return tuple(self._resolved[offset] for offset in offsets)

    def _constraint(self, path: list[str], source_id: int, attributes: list[str]) -> ExpandedConstraint:
        namespace = tuple(path)
        operation = typing.cast("BasicEquation | BasicTransform", self.contexts[namespace].constituent(source_id))
        return ExpandedConstraint(namespace, operation, frozenset(attributes))

    def expand(self, path: tuple[str, ...]) -> ExpansionSnapshot:
        """Open one encountered child; nested children remain explicitly unresolved.

        Reopening an expanded path is a no-op. Unknown paths raise KeyError.
        Newly exposed attributes are also interrogated in open ancestor contexts.
        """
        self._expand(path)
        return self.snapshot()

    def _expand(self, path: tuple[str, ...], source_id: int | None = None) -> None:
        if path in self.contexts:
            return
        native_path = list(path)
        if source_id is None:
            source_id = self._native.boundary_source_id(native_path)
        parent = self.contexts[path[:-1]]
        operation = typing.cast("SubSystemConstituent", parent.constituent(source_id))
        implementation = operation.implementation
        try:
            self._native.check_expand(native_path, id(implementation))
        except ValueError as error:
            raise BiltAnalysisError(str(error)) from error
        incidence = implementation.structural_analysis().incidence
        self._next_child = self._native.open_context(
            native_path, id(implementation), incidence.native, get_structural_cache()
        )
        self.contexts[path] = incidence

    def finish(self) -> ExpansionSnapshot:
        """Expand every encountered boundary and decode the resulting scope."""
        self.complete()
        return self.snapshot()

    def complete(self) -> None:
        """Expand every encountered boundary without decoding a snapshot."""
        while self._next_child is not None:
            path, source_id = self._next_child
            self._expand(tuple(path), source_id)

    def forward_producers(self) -> NativeForwardProducers | None:
        """Start producer inference without partitioning a completed expansion."""
        return self._native.forward_producers()

    def matching_preferences(
        self, forward: NativeForwardProducers
    ) -> tuple[NativeStructuralExpansion, NativeForwardProducers]:
        return self._native, forward

    def prefer_producers(self, graph: NativeMatchingGraph, forward: NativeForwardProducers | None) -> None:
        """Apply producer preferences to a candidate graph for the root model."""
        if forward is not None:
            self._native.prefer_producers(forward, graph)

    def preferred_child_boundaries(self, forward: NativeForwardProducers, output: str) -> dict[str, frozenset[str]]:
        """Project the inferred routes onto the immediate children of this expansion."""
        return {name: frozenset(ports) for name, ports in self._native.preferred_child_boundaries(forward, output)}

    def incidence(self) -> NativeExpandedIncidence:
        """Index the completed scope in native source-row order."""
        try:
            return self._native.incidence() if self._session is None else self._session.expanded_incidence()
        except ValueError as error:
            raise BiltAnalysisError(str(error)) from error


def _prefix(namespace: tuple[str, ...]) -> str:
    return ".".join((*namespace, "")) if namespace else ""
