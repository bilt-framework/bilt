"""Numerical root solving and independent residual validation."""

import importlib
import typing

import numpy as np

from bilt._backend._errors import BiltNonlinearConvergenceError, BiltUnsupportedSolveError

if typing.TYPE_CHECKING:
    from collections.abc import Callable

    from bilt._solve_options import SolveOptions


def solve_nonlinear(  # noqa: C901, PLR0913
    sides: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    initial: np.ndarray,
    *,
    jacobian: Callable[[np.ndarray], np.ndarray] | None,
    scales: np.ndarray | None,
    bounds: tuple[np.ndarray, np.ndarray],
    options: SolveOptions,
) -> np.ndarray:
    """Use scaled trust-region least squares, accepting only checked roots."""
    try:
        optimize = importlib.import_module("scipy.optimize")
    except ModuleNotFoundError as error:
        if error.name != "scipy":
            raise
        msg = "install Bilt with the 'nonlinear' extra to use nonlinear solving"
        raise BiltUnsupportedSolveError(msg) from error

    def checked_sides(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        try:
            with np.errstate(all="ignore"):
                left, right = sides(values)
        except (ArithmeticError, TypeError, ValueError) as error:
            msg = "equations could not be evaluated as real scalar values"
            raise BiltNonlinearConvergenceError(msg) from error
        if not (np.isfinite(left).all() and np.isfinite(right).all()):
            msg = "equation evaluation produced non-finite values"
            raise BiltNonlinearConvergenceError(msg)
        return left, right

    left, right = checked_sides(initial)
    scale = np.maximum(np.abs(left), np.abs(right))
    scale = np.where(scale == 0, 1.0, np.maximum(scale, np.finfo(float).tiny))

    def residual(values: np.ndarray) -> np.ndarray:
        try:
            lhs, rhs = checked_sides(values)
        except BiltNonlinearConvergenceError:
            # Trust-region methods can reject a trial outside the equation domain.
            return np.full(initial.shape, np.inf)
        return lhs / scale - rhs / scale

    def derivative(values: np.ndarray) -> np.ndarray:
        assert jacobian is not None  # noqa: S101
        with np.errstate(all="ignore"):
            return jacobian(values) / scale[:, None]

    if jacobian is not None:
        try:
            if not np.isfinite(derivative(initial)).all():
                jacobian = None
        except ArithmeticError, ValueError, TypeError:
            jacobian = None
    try:
        result = optimize.least_squares(
            residual,
            initial,
            jac=derivative if jacobian is not None else "2-point",
            x_scale=scales if scales is not None else "jac",
            bounds=bounds,
            max_nfev=options.max_evaluations,
            ftol=None,
            gtol=None,
            xtol=1e-12,
        )
    except (ArithmeticError, ValueError, TypeError) as error:
        msg = f"root solver failed: {error}"
        raise BiltNonlinearConvergenceError(msg) from error
    solution = np.asarray(result.x, dtype=float)
    if not np.isfinite(solution).all() or np.any(solution < bounds[0]) or np.any(solution > bounds[1]):
        msg = "solver produced a non-finite or out-of-bounds solution"
        raise BiltNonlinearConvergenceError(msg)
    left, right = checked_sides(solution)
    # Use final equality magnitudes, not the starting row scale, for acceptance.
    # A very poor guess must not relax the residual contract.
    final_scale = np.maximum(1.0, np.maximum(np.abs(left), np.abs(right)))
    error = np.abs(left / final_scale - right / final_scale)
    tolerance = options.atol / final_scale + options.rtol * np.maximum(
        np.abs(left / final_scale), np.abs(right / final_scale)
    )
    if not np.all(error <= tolerance):
        msg = (
            f"root solver did not converge to a residual-checked solution "
            f"({result.message}; maximum scaled residual {np.max(error):.3g}; evaluations {result.nfev})"
        )
        raise BiltNonlinearConvergenceError(msg)
    return solution
