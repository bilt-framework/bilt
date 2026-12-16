"""Opt-in snapshots of the full coordinate system before route elimination."""

import contextlib
import contextvars
import dataclasses
import typing

from bilt._preview import require_preview

if typing.TYPE_CHECKING:
    from collections.abc import Generator

    import numpy as np

    from bilt.core._structural_analysis._compact_incidence import ResidualCoordinate, UnknownCoordinate


@dataclasses.dataclass(frozen=True, slots=True, eq=False)
class CoordinateAssembly:
    """Numerical matrix and coordinate provenance before prescribed values are eliminated.

    Row equation indices refer to the implementation's primitive equation order.
    Coordinate indices are positions, not coordinate labels. Arrays are copies.
    """

    matrix: np.ndarray
    rhs: np.ndarray
    columns: tuple[UnknownCoordinate, ...]
    rows: tuple[ResidualCoordinate, ...]
    prescribed: tuple[tuple[UnknownCoordinate, float], ...]


_assemblies: contextvars.ContextVar[list[CoordinateAssembly] | None] = contextvars.ContextVar(
    "bilt_coordinate_assemblies", default=None
)


@contextlib.contextmanager
def capture_coordinate_assemblies(*, preview: bool = False) -> Generator[list[CoordinateAssembly]]:
    """Capture full assembled coordinate equations for independent assessment.

    Only executed partial-coordinate plans are captured. Nested scopes are
    independent. Capturing does not itself establish assembly correctness.
    """
    require_preview("mathematical_verification", enabled=preview)
    assemblies: list[CoordinateAssembly] = []
    token = _assemblies.set(assemblies)
    try:
        yield assemblies
    finally:
        _assemblies.reset(token)


def record_coordinate_assembly(
    matrix: np.ndarray,
    rhs: np.ndarray,
    columns: dict[UnknownCoordinate, int],
    rows: dict[ResidualCoordinate, int],
    prescribed: dict[UnknownCoordinate, float],
) -> None:
    """Snapshot the assembled arrays only during explicit capture."""
    if (assemblies := _assemblies.get()) is not None:
        coefficients, vector = matrix.copy(), rhs.copy()
        coefficients.setflags(write=False)
        vector.setflags(write=False)
        assemblies.append(
            CoordinateAssembly(
                coefficients,
                vector,
                tuple(sorted(columns, key=columns.__getitem__)),
                tuple(sorted(rows, key=rows.__getitem__)),
                tuple(prescribed.items()),
            )
        )
