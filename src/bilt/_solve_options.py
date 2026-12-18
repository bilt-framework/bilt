"""Context-local starting values for numerical equation solves."""

import contextlib
import contextvars
import types
import typing

from bilt._preview import require_preview

if typing.TYPE_CHECKING:
    from collections.abc import Generator, Mapping

_guesses: contextvars.ContextVar[Mapping[str, object]] = contextvars.ContextVar(
    "bilt_initial_guesses", default=types.MappingProxyType({})
)


def current_initial_guesses() -> Mapping[str, object]:
    """Return runtime guesses, which are never part of the input boundary."""
    return _guesses.get()


@contextlib.contextmanager
def solve_options(*, initial_guesses: Mapping[str, object] | None = None) -> Generator[None]:
    """Supply starting values for scalar nonlinear blocks in the current scope."""
    require_preview("nonlinear_solving")
    token = _guesses.set(types.MappingProxyType(dict(initial_guesses or {})))
    try:
        yield
    finally:
        _guesses.reset(token)
