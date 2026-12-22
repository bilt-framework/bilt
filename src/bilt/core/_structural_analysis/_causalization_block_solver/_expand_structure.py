"""Expand relevant subsystem structure without selecting execution routes."""

__all__ = ["ExpansionSnapshot", "StructuralExpansion"]

import dataclasses
import typing

from bilt._native import NativeStructuralExpansion
from bilt.core._errors import BiltAnalysisError
from bilt.core._structural_analysis._causalization_block_solver._structural_scope import (
    StructuralBoundary,
    inspect_indexed_structure,
)

if typing.TYPE_CHECKING:
    import collections.abc

    from bilt._native import NativeExpandedIncidence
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

    def __init__(self, incidence: FullIncidenceGraph, available: collections.abc.Set[str], output: str) -> None:
        self.contexts: dict[tuple[str, ...], FullIncidenceGraph] = {(): incidence}
        self._native = NativeStructuralExpansion(list(incidence.planning_names), sorted(available), output)
        self._drain()

    def snapshot(self) -> ExpansionSnapshot:
        """Capture discovered constraints and unresolved boundaries without opening children."""
        attributes, available, rows, boundaries, expanded_paths, query_count = self._native.snapshot()
        return ExpansionSnapshot(
            constraints=tuple(
                ExpandedConstraint(
                    tuple(path),
                    typing.cast("BasicEquation | BasicTransform", self.contexts[tuple(path)].constituent(source_id)),
                    frozenset(attributes),
                )
                for path, source_id, attributes in rows
            ),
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

    def expand(self, path: tuple[str, ...]) -> ExpansionSnapshot:
        """Open one encountered child; nested children remain explicitly unresolved.

        Reopening an expanded path is a no-op. Unknown paths raise KeyError.
        Newly exposed attributes are also interrogated in open ancestor contexts.
        """
        self._expand(path)
        return self.snapshot()

    def _expand(self, path: tuple[str, ...]) -> None:
        native_path = list(path)
        if self._native.is_expanded(native_path):
            return
        source_id = self._native.boundary_source_id(native_path)
        parent = self.contexts[path[:-1]]
        operation = typing.cast("SubSystemConstituent", parent.constituent(source_id))
        implementation = operation.implementation
        try:
            self._native.check_expand(native_path, id(implementation))
        except ValueError as error:
            raise BiltAnalysisError(str(error)) from error
        incidence = implementation.structural_analysis().incidence
        self._native.open_context(native_path, id(implementation), list(incidence.planning_names))
        self.contexts[path] = incidence
        self._drain()

    def finish(self) -> ExpansionSnapshot:
        """Expand every encountered boundary without building a graph view."""
        while paths := self._native.boundary_paths():
            self._expand(tuple(paths[0]))
        return self.snapshot()

    def incidence(self) -> NativeExpandedIncidence:
        """Index the completed scope in native source-row order."""
        try:
            return self._native.incidence()
        except ValueError as error:
            raise BiltAnalysisError(str(error)) from error

    def _drain(self) -> None:
        while query := self._native.next_query():
            namespace, supplied, required = query
            scope = inspect_indexed_structure(self.contexts[tuple(namespace)], frozenset(supplied), frozenset(required))
            self._native.merge_indexed_scope(namespace, scope)


def _prefix(namespace: tuple[str, ...]) -> str:
    return ".".join((*namespace, "")) if namespace else ""
