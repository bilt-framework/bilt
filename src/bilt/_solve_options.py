"""Scoped numerical solve policy, independent of backend selection."""

import contextlib
import contextvars
import dataclasses
import math
import types
import typing

from bilt._preview import require_preview

if typing.TYPE_CHECKING:
    from collections.abc import Generator, Mapping


@dataclasses.dataclass(frozen=True)
class SolveOptions:
    initial_guesses: Mapping[str, object]
    variable_scales: Mapping[str, object]
    bounds: Mapping[str, tuple[object, object]]
    rtol: float
    atol: float
    max_evaluations: int | None


_DEFAULT = SolveOptions(
    types.MappingProxyType({}), types.MappingProxyType({}), types.MappingProxyType({}), 1e-8, 1e-10, None
)
_options: contextvars.ContextVar[SolveOptions] = contextvars.ContextVar("solve_options", default=_DEFAULT)


def current_solve_options() -> SolveOptions:
    return _options.get()


@contextlib.contextmanager
def solve_options(  # noqa: PLR0913
    *,
    initial_guesses: Mapping[str, object] | None = None,
    variable_scales: Mapping[str, object] | None = None,
    bounds: Mapping[str, tuple[object, object]] | None = None,
    rtol: float = 1e-8,
    atol: float = 1e-10,
    max_evaluations: int | None = None,
) -> Generator[None]:
    """Opt into scalar nonlinear solves without changing the selected backend.

    Names are relative to the evaluated model root, including subsystem paths.
    Guesses, scales and bounds use the same units as the corresponding ports.
    Options are read at execution time and never become equation inputs.
    """
    require_preview("nonlinear_solving")
    if not all(math.isfinite(value) and value > 0 for value in (rtol, atol)):
        msg = "Solve tolerances must be positive and finite."
        raise ValueError(msg)
    if max_evaluations is not None and (type(max_evaluations) is not int or max_evaluations <= 0):
        msg = "max_evaluations must be positive."
        raise ValueError(msg)
    options = SolveOptions(
        types.MappingProxyType(dict(initial_guesses or {})),
        types.MappingProxyType(dict(variable_scales or {})),
        types.MappingProxyType(dict(bounds or {})),
        rtol,
        atol,
        max_evaluations,
    )
    token = _options.set(options)
    try:
        yield
    finally:
        _options.reset(token)
