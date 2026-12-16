"""Opt-in numerical evidence for assembled linear systems, not formal proofs."""

import contextlib
import contextvars
import dataclasses
import typing

import numpy as np

from bilt._preview import require_preview

if typing.TYPE_CHECKING:
    from collections.abc import Generator

_MATRIX_RANK = 2


@dataclasses.dataclass(frozen=True, slots=True)
class LinearSystemDiagnostics:
    """Floating-point diagnostics for one numerical system in a batch."""

    batch_index: tuple[int, ...]
    residual_inf: float
    backward_error_inf: float
    componentwise_backward_error: float
    condition_2_estimate: float | None


@dataclasses.dataclass(frozen=True, slots=True)
class LinearSolveReport:
    """Evidence about an assembled matrix, not its source equations or assembly."""

    batch_shape: tuple[int, ...]
    systems: tuple[LinearSystemDiagnostics, ...]


def _ratio(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0 if numerator == 0 else float("inf")
    return numerator / denominator


def _assess_one(
    matrix: np.ndarray, rhs: np.ndarray, solution: np.ndarray, index: tuple[int, ...]
) -> LinearSystemDiagnostics:
    with np.errstate(over="ignore", invalid="ignore"):
        residual = np.abs(rhs - matrix @ solution)
        residual_inf = float(np.max(residual))
        matrix_inf = float(np.linalg.norm(matrix, ord=np.inf))
        solution_inf = float(np.max(np.abs(solution)))
        rhs_inf = float(np.max(np.abs(rhs)))
        scale = matrix_inf * solution_inf + rhs_inf
        row_scales = np.abs(matrix) @ np.abs(solution) + np.abs(rhs)
    if not np.isfinite(residual).all() or not np.isfinite(row_scales).all() or not np.isfinite(scale):
        msg = "Linear diagnostics overflowed; rescale the numerical system before assessment."
        raise ValueError(msg)
    componentwise = max(_ratio(float(r), float(s)) for r, s in zip(residual, row_scales, strict=True))
    try:
        condition = float(np.linalg.cond(matrix))
    except np.linalg.LinAlgError:
        condition = None
    if condition is not None and np.isnan(condition):
        condition = None
    return LinearSystemDiagnostics(index, residual_inf, _ratio(residual_inf, scale), componentwise, condition)


def assess_linear_solution(
    matrix: object, rhs: object, solution: object, *, preview: bool = False
) -> LinearSolveReport:
    """Assess a candidate solution of a nonempty square system or batch.

    The arrays must use consistent numerical coordinates and have shapes
    (..., n, n), (..., n), (..., n). Residuals and backward errors are
    computed in at least double precision; condition numbers are 2-norm
    estimates. None indicates an unavailable estimate. Infinity is not
    a proof of singularity. No solver is called and no tolerance is
    imposed. All diagnostics are estimates, not rigorous error bounds.
    """
    require_preview("mathematical_verification", enabled=preview)
    a, b, x = np.asarray(matrix), np.asarray(rhs), np.asarray(solution)
    if (
        a.ndim < _MATRIX_RANK
        or a.shape[-2] != a.shape[-1]
        or a.shape[-1] == 0
        or b.shape != a.shape[:-1]
        or x.shape != b.shape
    ):
        msg = "Expected nonempty square trailing matrix axes and matching right-hand-side and solution vectors."
        raise ValueError(msg)
    if any(array.dtype.kind not in "biufc" for array in (a, b, x)):
        msg = "Linear diagnostics require real or complex numerical arrays."
        raise ValueError(msg)
    dtype = np.result_type(a, b, x, np.float64)
    a, b, x = a.astype(dtype), b.astype(dtype), x.astype(dtype)
    if not all(np.isfinite(array).all() for array in (a, b, x)):
        msg = "Linear diagnostics require finite coefficients, right-hand sides and candidate solutions."
        raise ValueError(msg)
    batch_shape = a.shape[:-2]
    return LinearSolveReport(batch_shape, tuple(_assess_one(a[i], b[i], x[i], i) for i in np.ndindex(batch_shape)))


_reports: contextvars.ContextVar[list[LinearSolveReport] | None] = contextvars.ContextVar(
    "bilt_linear_solve_diagnostics", default=None
)


@contextlib.contextmanager
def capture_linear_solves(*, preview: bool = False) -> Generator[list[LinearSolveReport]]:
    """Collect reports for NumPy linear solves actually executed in this scope.

    Nested scopes collect independently. Cached results and JAX solves are
    not captured. An assessment failure is reported to the caller. Capture
    adds numerical work, including a dense condition-number estimate.
    """
    require_preview("mathematical_verification", enabled=preview)
    reports: list[LinearSolveReport] = []
    token = _reports.set(reports)
    try:
        yield reports
    finally:
        _reports.reset(token)


def record_linear_solve(matrix: object, rhs: object, solution: object) -> None:
    """Record evidence only when an explicit capture scope is active."""
    if (reports := _reports.get()) is not None:
        reports.append(assess_linear_solution(matrix, rhs, solution, preview=True))
