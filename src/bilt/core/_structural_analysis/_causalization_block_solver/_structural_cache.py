"""Reuse local structural inspections within one analysis or evaluation batch."""

__all__ = ["evaluation_batch", "get_structural_cache", "structural_cache_scope"]

import contextlib
import contextvars
import dataclasses
import typing

if typing.TYPE_CHECKING:
    import collections.abc

    from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import FullIncidenceGraph
    from bilt.core._structural_analysis._causalization_block_solver._structural_scope import StructuralScope


type StructuralCache = dict[tuple[FullIncidenceGraph, frozenset[str], frozenset[str]], StructuralScope]


@dataclasses.dataclass(slots=True)
class _Scope:
    cache: StructuralCache | None


_scope: contextvars.ContextVar[_Scope | None] = contextvars.ContextVar("bilt_structural_cache", default=None)


def get_structural_cache() -> StructuralCache | None:
    """Return the active structural inspection cache."""
    scope = _scope.get()
    return scope.cache if scope is not None else None


@contextlib.contextmanager
def evaluation_batch() -> collections.abc.Generator[None]:
    """Reuse structural inspections across related evaluations in one batch."""
    with structural_cache_scope():
        yield


@contextlib.contextmanager
def structural_cache_scope() -> collections.abc.Generator[StructuralCache]:
    """Share structural evidence with nested calls and reset after the outer call.

    Structural results do not depend on execution failure knowledge. Route-cache
    invalidation therefore leaves this cache intact until the request ends.
    """
    existing = get_structural_cache()
    if existing is not None:
        yield existing
        return

    cache: StructuralCache = {}
    scope = _Scope(cache)
    token = _scope.set(scope)
    try:
        yield cache
    finally:
        scope.cache = None
        _scope.reset(token)
