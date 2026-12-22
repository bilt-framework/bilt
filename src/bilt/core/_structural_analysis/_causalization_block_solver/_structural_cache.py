"""Reuse local structural inspections within one analysis or evaluation batch."""

__all__ = ["get_structural_cache", "structural_cache_scope"]

import contextlib
import contextvars
import dataclasses
import typing

from bilt._native import NativeScopeCache

if typing.TYPE_CHECKING:
    import collections.abc


@dataclasses.dataclass(slots=True)
class _Scope:
    cache: NativeScopeCache | None


_scope: contextvars.ContextVar[_Scope | None] = contextvars.ContextVar("bilt_structural_cache", default=None)


def get_structural_cache() -> NativeScopeCache | None:
    """Return the active structural inspection cache."""
    scope = _scope.get()
    return scope.cache if scope is not None else None


@contextlib.contextmanager
def structural_cache_scope() -> collections.abc.Generator[NativeScopeCache]:
    """Share structural evidence with nested calls and reset after the outer call.

    Structural results do not depend on execution failure knowledge. Route-cache
    invalidation therefore leaves this cache intact until the request ends.
    """
    existing = get_structural_cache()
    if existing is not None:
        yield existing
        return

    cache = NativeScopeCache()
    scope = _Scope(cache)
    token = _scope.set(scope)
    try:
        yield cache
    finally:
        scope.cache = None
        _scope.reset(token)
