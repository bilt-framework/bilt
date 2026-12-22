"""Reuse child-route queries within an analysis or evaluation batch."""

__all__ = ["invalidate_route_cache", "route_cache_scope"]

import contextlib
import contextvars
import dataclasses
import typing

if typing.TYPE_CHECKING:
    import collections.abc


type RouteCache = dict[tuple[object, frozenset[str], str, tuple[bool, int | None]], frozenset[str] | None]


@dataclasses.dataclass(slots=True)
class _Scope:
    cache: RouteCache | None
    generation: object


_generation = object()
_scope: contextvars.ContextVar[_Scope | None] = contextvars.ContextVar("bilt_route_cache", default=None)


@contextlib.contextmanager
def route_cache_scope() -> collections.abc.Generator[RouteCache]:
    """Share route answers until the outermost route scope exits."""
    generation = _generation
    scope = _scope.get()
    if scope is not None and scope.cache is not None:
        if scope.generation is not generation:
            # An in-flight query can finish writing to the old dictionary.
            # A query in the new generation will only consult the new one.
            scope.cache = {}
            scope.generation = generation
        yield scope.cache
        return

    cache: RouteCache = {}
    scope = _Scope(cache, generation)
    token = _scope.set(scope)
    try:
        yield cache
    finally:
        scope.cache = None
        _scope.reset(token)


def invalidate_route_cache() -> None:
    """Expire routes in every scope that may depend on a rejected formulation."""
    global _generation  # noqa: PLW0603 - analysers can outlive individual contexts
    _generation = object()
