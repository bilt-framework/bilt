"""Inspect local model structure without selecting an execution route."""

__all__ = ["StructuralAnalysis", "StructuralBoundary", "StructuralScope", "inspect_structure"]

import dataclasses
import typing
from collections.abc import Collection
from functools import cached_property

from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import FullIncidenceGraph
from bilt.core._structural_analysis._causalization_block_solver._structural_cache import get_structural_cache

if typing.TYPE_CHECKING:
    import collections.abc

    from bilt._native import NativeLocalScope
    from bilt.core._equation import BasicEquation
    from bilt.core._model_constituent import BiltModelConstituent
    from bilt.core._sub_system import SubSystemConstituent
    from bilt.core._transform import BasicTransform


@dataclasses.dataclass(frozen=True)
class StructuralBoundary:
    """An unresolved child instance and the child-local ports reached so far.

    ``required`` records touched unknown ports, not a promise that the child
    can produce them. Parent constraints may also constrain these ports.
    ``available`` contains only supplied boundary values, not candidate outputs.
    """

    operation: SubSystemConstituent
    available: frozenset[str]
    required: frozenset[str]


@dataclasses.dataclass(frozen=True)
class StructuralScope:
    """Original local constraints and unresolved child references for a request.

    Names remain local to this implementation. A composing caller must qualify
    them by instance path, key constraints by path and source identity, and
    revisit parent scope when expansion exposes additional boundary connections.
    This is structural evidence, not a validity classification or execution plan.
    """

    constraints: tuple[BasicEquation | BasicTransform, ...]
    boundaries: tuple[StructuralBoundary, ...]
    attributes: frozenset[str]
    available: frozenset[str]
    required: frozenset[str]


class StructuralAnalysis(Collection["BiltModelConstituent"]):
    """Backend-independent source collection and lazy local topology owner.

    The collection interface also supports the independent exhaustive analyser
    without forcing that analyser to build a native incidence graph.
    """

    def __init__(self, constituents: collections.abc.Iterable[BiltModelConstituent]) -> None:
        self._constituents = tuple(constituents)

    def __iter__(self) -> collections.abc.Iterator[BiltModelConstituent]:
        return iter(self._constituents)

    def __len__(self) -> int:
        return len(self._constituents)

    def __contains__(self, value: object) -> bool:
        return value in self._constituents

    @cached_property
    def incidence(self) -> FullIncidenceGraph:
        """Shared backend-independent incidence graph, imported on first use."""
        return FullIncidenceGraph(self._constituents)

    @property
    def attribute_names(self) -> frozenset[str]:
        """Return local incidence names, including qualified child ports."""
        return frozenset(self.incidence.attribute_nodes)

    def inspect(
        self,
        available: collections.abc.Set[str],
        required: collections.abc.Set[str],
    ) -> StructuralScope:
        """Inspect this implementation level without selecting execution routes."""
        return inspect_structure(self.incidence, available, required)

    @staticmethod
    def inspect_boundary(boundary: StructuralBoundary) -> StructuralScope:
        """Query the child's analysis object, leaving nested children unresolved."""
        analysis = boundary.operation.implementation.structural_analysis()
        return analysis.inspect(boundary.available, boundary.required)


def inspect_structure(
    incidence: FullIncidenceGraph,
    available: collections.abc.Set[str],
    required: collections.abc.Set[str],
) -> StructuralScope:
    """Collect request-scoped primitives, stopping at supplied values and children.

    Equations contribute all their attributes. Transforms enter only through
    their declared output. No matching, isolation or backend operation is used;
    cycles and competing constraints are preserved. Unknown names remain visible.
    """
    return _inspect_cached_scope(incidence, available, required).view


def inspect_indexed_structure(
    incidence: FullIncidenceGraph,
    available: collections.abc.Set[str],
    required: collections.abc.Set[str],
) -> NativeLocalScope:
    """Return the cached native evidence without reconstructing model objects."""
    return _inspect_cached_scope(incidence, available, required).native


@dataclasses.dataclass(frozen=True)
class CachedScope:
    incidence: FullIncidenceGraph
    supplied: frozenset[str]
    targets: frozenset[str]
    native: NativeLocalScope

    @cached_property
    def view(self) -> StructuralScope:
        """Decode source objects only for callers requesting an inspection view."""
        incidence = self.incidence
        selected, child_ports, attributes = self.native.snapshot()
        constraints: dict[int, BasicEquation | BasicTransform] = {}
        for node in selected:
            constituent = typing.cast("BasicEquation | BasicTransform", incidence.constituent(node))
            constraints[id(constituent)] = constituent
        boundaries: list[StructuralBoundary] = []
        for node, available_ports, required_ports in child_ports:
            child = typing.cast("SubSystemConstituent", incidence.constituent(node))
            boundaries.append(
                StructuralBoundary(
                    operation=child,
                    available=frozenset(child.child_port(incidence.attribute(port)) for port in available_ports),
                    required=frozenset(child.child_port(incidence.attribute(port)) for port in required_ports),
                )
            )

        return StructuralScope(
            constraints=tuple(constraints.values()),
            boundaries=tuple(boundaries),
            attributes=self.targets | frozenset(incidence.attribute(node) for node in attributes),
            available=self.supplied,
            required=self.targets,
        )


def _inspect_cached_scope(
    incidence: FullIncidenceGraph,
    available: collections.abc.Set[str],
    required: collections.abc.Set[str],
) -> CachedScope:
    supplied = frozenset(available)
    targets = frozenset(required)
    cache = get_structural_cache()
    key = incidence, supplied, targets
    if cache is not None and key in cache:
        return cache[key]
    scope = CachedScope(incidence, supplied, targets, _scope_nodes(incidence, supplied, targets))
    if cache is not None:
        cache[key] = scope
    return scope


def _scope_nodes(incidence: FullIncidenceGraph, supplied: frozenset[str], targets: frozenset[str]) -> NativeLocalScope:
    """Query the shared native topology without materialising the matching graph."""
    return incidence.scope_nodes(supplied, targets)
