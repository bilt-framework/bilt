"""Expand relevant subsystem structure without selecting execution routes."""

__all__ = ["ExpansionSnapshot", "StructuralExpansion"]

import dataclasses
import functools
import typing

from bilt._native import NativeStructuralExpansion
from bilt.core._errors import BiltAnalysisError
from bilt.core._structural_analysis._causalization_block_solver._structural_scope import (
    StructuralBoundary,
    inspect_structure,
)
from bilt.core._transform import BasicTransform

if typing.TYPE_CHECKING:
    import collections.abc

    from bilt.core._equation import BasicEquation
    from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import FullIncidenceGraph
    from bilt.core._structural_analysis._causalization_block_solver._structural_scope import StructuralScope
    from bilt.core._sub_system import SubSystemConstituent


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

    def incidence_table(self) -> tuple[dict[str, int], list[tuple[int, int]]]:
        """Index the definitive unknown incidence in source-row order."""
        if not self.complete:
            message = "Cannot build definitive structural incidence with unresolved subsystem boundaries."
            raise BiltAnalysisError(message)
        attributes = {name: index for index, name in enumerate(sorted(self.attributes - self.available))}
        edges = [
            (node, attributes[attribute])
            for node, constraint in enumerate(self.constraints, start=len(attributes))
            for attribute in sorted(constraint.attributes - self.available)
        ]
        return attributes, edges


@dataclasses.dataclass(frozen=True)
class _Context:
    query: collections.abc.Callable[
        [collections.abc.Set[str], collections.abc.Set[str]],
        StructuralScope,
    ]
    sources: dict[int, object]


class StructuralExpansion:
    """Resume structural discovery by explicitly selecting unresolved child paths.

    Each action drains local and already-open ancestor queries to a fixed point.
    Newly encountered children stay opaque until expand() is called for them.
    This state is request-local and never consults matching or execution failures.
    """

    def __init__(self, incidence: FullIncidenceGraph, available: collections.abc.Set[str], output: str) -> None:
        self.contexts: dict[tuple[str, ...], _Context] = {
            (): _Context(functools.partial(inspect_structure, incidence), _source_map(incidence.constituents))
        }
        self._native = NativeStructuralExpansion(sorted(incidence.attribute_nodes), sorted(available), output)
        self._drain()

    def snapshot(self) -> ExpansionSnapshot:
        """Capture discovered constraints and unresolved boundaries without opening children."""
        attributes, available, rows, boundaries, expanded_paths, query_count = self._native.snapshot()
        return ExpansionSnapshot(
            constraints=tuple(
                ExpandedConstraint(
                    tuple(path),
                    typing.cast("BasicEquation | BasicTransform", self.contexts[tuple(path)].sources[source_id]),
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
                            "SubSystemConstituent", self.contexts[tuple(path[:-1])].sources[source_id]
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
        operation = typing.cast("SubSystemConstituent", parent.sources[source_id])
        implementation = operation.implementation
        try:
            self._native.check_expand(native_path, id(implementation))
        except ValueError as error:
            raise BiltAnalysisError(str(error)) from error
        analysis = implementation.structural_analysis()
        self._native.open_context(native_path, id(implementation), sorted(analysis.attribute_names))
        self.contexts[path] = _Context(analysis.inspect, _source_map(analysis.incidence.constituents))
        self._drain()

    def finish(self) -> ExpansionSnapshot:
        """Expand every encountered boundary without building a graph view."""
        while paths := self._native.boundary_paths():
            self._expand(tuple(paths[0]))
        return self.snapshot()

    def _drain(self) -> None:
        while query := self._native.next_query():
            namespace, supplied, required = query
            path = tuple(namespace)
            scope = self.contexts[path].query(set(supplied), set(required))
            rows = []
            for constraint in scope.constraints:
                connected = set(constraint.__bilt_parameters__)
                if isinstance(constraint, BasicTransform):
                    connected.add(constraint.__bilt_name__)
                rows.append((id(constraint), sorted(connected)))
            boundaries = [
                (
                    id(boundary.operation),
                    boundary.operation.__bilt_name__,
                    sorted(boundary.available),
                    sorted(boundary.required),
                )
                for boundary in scope.boundaries
            ]
            self._native.merge_scope(namespace, rows, boundaries, sorted(scope.attributes))


def _prefix(namespace: tuple[str, ...]) -> str:
    return ".".join((*namespace, "")) if namespace else ""


def _source_map(constituents: typing.Iterable[object]) -> dict[int, object]:
    return {id(constituent): constituent for constituent in constituents}
