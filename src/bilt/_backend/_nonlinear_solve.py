"""Bounded, deterministic real scalar root finding for the Python backend."""

import typing

import numpy as np

from bilt._backend._errors import BiltBackendError

if typing.TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    type Vector = NDArray[np.float64]

_MAX_ITERATIONS = 60
_MAX_BACKTRACKS = 12
_TOLERANCE = 1e-9
_DIFFERENCE_STEP = 1e-6


class BiltNonlinearSolveError(BiltBackendError):
    """No acceptable real solution was found by the heuristic."""


def _scalar(value: object) -> float:
    array = np.asarray(value)
    if array.ndim != 0 or array.dtype.kind not in "iuf":
        message = "Nonlinear solve requires real scalar values."
        raise BiltNonlinearSolveError(message)
    result = float(array.item())
    if not np.isfinite(result):
        message = "Nonlinear solve requires finite values."
        raise BiltNonlinearSolveError(message)
    return result


def solve_nonlinear(
    rows: tuple[Callable[..., object], ...], inputs: tuple[object, ...], size: int
) -> tuple[float, ...]:
    """Find the first verified root from fixed, input-scaled starting points."""
    values = tuple(_scalar(value) for value in inputs)

    def evaluate(x: Vector) -> tuple[Vector, Vector] | None:
        try:
            with np.errstate(all="raise"):
                sides = np.asarray([row(*map(float, x), *values) for row in rows])
                if sides.shape != (size, 2) or sides.dtype.kind not in "iuf" or not np.all(np.isfinite(sides)):
                    return None
                left = np.asarray(sides[:, 0], dtype=np.float64)
                right = np.asarray(sides[:, 1], dtype=np.float64)
                residual = left - right
                scale = np.maximum(1.0, np.maximum(np.abs(left), np.abs(right)))
                return residual, scale
        except (ArithmeticError, ValueError):
            return None

    magnitude = max((1.0, *(abs(value) for value in values)))
    scales = dict.fromkeys((1.0, magnitude**0.5, magnitude, 0.0, -1.0, -(magnitude**0.5), -magnitude))
    for seed in scales:
        candidate = _newton(evaluate, np.full(size, seed, dtype=np.float64))
        if candidate is not None:
            return tuple(map(float, candidate))
    message = f"Nonlinear solve did not converge to a verified real root ({size} unknowns)."
    raise BiltNonlinearSolveError(message)


def _jacobian(
    evaluate: Callable[[Vector], tuple[Vector, Vector] | None], x: Vector, residual: Vector, scale: Vector
) -> Vector | None:
    columns = []
    for index in range(x.size):
        step = _DIFFERENCE_STEP * max(1.0, abs(float(x[index])))
        trial = x.copy()
        trial[index] += step
        shifted = evaluate(trial)
        if shifted is None:
            trial[index] = x[index] - step
            shifted = evaluate(trial)
            step = -step
        if shifted is None:
            return None
        columns.append((shifted[0] - residual) / scale / step)
    matrix = np.column_stack(columns)
    return matrix if np.all(np.isfinite(matrix)) else None


def _newton(
    evaluate: Callable[[Vector], tuple[Vector, Vector] | None], x: Vector
) -> Vector | None:
    initial = evaluate(x)
    if initial is None:
        return None
    scale = initial[1]
    for _ in range(_MAX_ITERATIONS):
        current = evaluate(x)
        if current is None:
            return None
        residual, local_scale = current
        jacobian = _jacobian(evaluate, x, residual, scale)
        if jacobian is None:
            return None
        try:
            if np.max(np.abs(residual / local_scale)) <= _TOLERANCE:
                # Do not accept an obviously rank-deficient stationary point.
                return x if np.linalg.matrix_rank(jacobian) == x.size else None
            direction = np.linalg.solve(jacobian, -residual / scale)
        except np.linalg.LinAlgError:
            return None
        if not np.all(np.isfinite(direction)):
            return None
        norm = np.max(np.abs(residual / scale))
        for backtrack in range(_MAX_BACKTRACKS):
            trial = x + direction * (0.5**backtrack)
            shifted = evaluate(trial)
            if shifted is not None and np.max(np.abs(shifted[0] / scale)) < norm:
                x = trial
                break
        else:
            return None
    return None
