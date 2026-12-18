"""Numerical root solving and residual validation for scalar equation blocks."""

import importlib
import typing

import numpy as np

from bilt._backend._errors import BiltNonlinearConvergenceError, BiltUnsupportedSolveError

if typing.TYPE_CHECKING:
    import collections.abc

_RESIDUAL_TOLERANCE = 1e-8


def solve_nonlinear(
    sides: collections.abc.Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]], initial: np.ndarray
) -> np.ndarray:
    """Solve scaled residuals and independently check the original equalities."""
    # SciPy is optional, and importing Bilt must not import the solver.
    try:
        optimize = importlib.import_module("scipy.optimize")
    except ModuleNotFoundError as error:
        if error.name != "scipy":
            raise
        message = "install Bilt with the 'nonlinear' extra to use nonlinear solving"
        raise BiltUnsupportedSolveError(message) from error

    def checked_sides(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        try:
            with np.errstate(all="ignore"):
                left, right = sides(values)
        except (ArithmeticError, TypeError, ValueError) as error:
            message = "equations could not be evaluated as real scalar values"
            raise BiltNonlinearConvergenceError(message) from error
        if not (np.isfinite(left).all() and np.isfinite(right).all()):
            message = "equation evaluation produced non-finite values"
            raise BiltNonlinearConvergenceError(message)
        return left, right

    left, right = checked_sides(initial)
    scale = np.maximum(1.0, np.maximum(np.abs(left), np.abs(right)))

    def residual(values: np.ndarray) -> np.ndarray:
        lhs, rhs = checked_sides(values)
        return lhs / scale - rhs / scale

    result = optimize.root(residual, initial, method="hybr")
    solution = np.asarray(result.x, dtype=float)
    if not np.isfinite(solution).all():
        message = "solver produced a non-finite solution"
        raise BiltNonlinearConvergenceError(message)
    left, right = checked_sides(solution)
    final_scale = np.maximum(1.0, np.maximum(np.abs(left), np.abs(right)))
    if not result.success or not np.all(np.abs(left / final_scale - right / final_scale) <= _RESIDUAL_TOLERANCE):
        message = f"root solver did not converge to a residual-checked solution ({result.message})"
        raise BiltNonlinearConvergenceError(message)
    return solution
