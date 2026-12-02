"""Linear-solve intrinsic and runtime validation shared by backends."""

import typing

import numpy as np

from bilt._backend._errors import BiltLinearSolveError
from bilt._backend._linear_assembly import LinearLayout, assemble_joint, assemble_pointwise, project_joint

LINEAR_SOLVE_INTRINSIC_NAME = "__bilt_solve_linear__"
LINEAR_BASIS_INTRINSIC_NAME = "__bilt_linear_basis__"
LINEAR_EXPAND_INTRINSIC_NAME = "__bilt_linear_expand__"
LINEAR_ZERO_INTRINSIC_NAME = "__bilt_linear_zero__"
if typing.TYPE_CHECKING:
    import types

_MATRIX_RANK = 2
_RESIDUAL_FACTOR = 8


def validate_linear_shapes(matrix_shape: tuple[int, ...], rhs_shape: tuple[int, ...]) -> None:
    """Require matching matrix/vector axes, preserving empty square systems."""
    if len(matrix_shape) < _MATRIX_RANK or rhs_shape != matrix_shape[:-1]:
        problem = "expected trailing matrix axes and matching right-hand-side vectors"
        raise BiltLinearSolveError(problem)
    if matrix_shape[-2] < matrix_shape[-1]:
        problem = "underdetermined linear system: fewer scalar equations than unknowns"
        raise BiltLinearSolveError(problem)
    if matrix_shape[-1] == 0 and matrix_shape[-2] != 0:
        problem = "rectangular linear systems with no unknowns are not supported"
        raise BiltLinearSolveError(problem)


def validate_linear_inputs(matrix: object, rhs: object) -> None:
    """Reject non-finite data before reporting a numerical solve failure."""
    if not np.isfinite(np.asarray(matrix)).all() or not np.isfinite(np.asarray(rhs)).all():
        problem = "coefficients and right-hand side must be finite"
        raise BiltLinearSolveError(problem)


def validate_linear_solution(matrix: object, rhs: object, solution: object) -> None:
    """Reject invalid inputs and failed solves, including JAX's singular NaNs."""
    validate_linear_inputs(matrix, rhs)
    if not np.isfinite(np.asarray(solution)).all():
        problem = "the matrix is singular or the solution is non-finite"
        raise BiltLinearSolveError(problem)


def rectangular_solution(matrix: object, rhs: object, *, xp: types.ModuleType) -> tuple[object, object, object]:
    """Return a candidate solution and device-compatible rank/consistency flags.

    A reduced SVD reveals numerical rank using max(m, n) * eps * sigma_max.
    Accept only full column rank and a componentwise backward error no larger
    than 8 * max(m, n) * eps. This is a floating-point equality check, not
    permission to fit inconsistent constraints.
    """
    coefficients = xp.asarray(matrix)
    values = xp.asarray(rhs)
    left, singular, right = xp.linalg.svd(coefficients, full_matrices=False)
    relative = max(coefficients.shape[-2:]) * xp.finfo(singular.dtype).eps
    retained = singular > relative * singular[..., :1]
    full_rank = xp.all(retained)
    projected = (xp.swapaxes(left.conj(), -1, -2) @ values[..., None])[..., 0]
    scaled = xp.where(retained, projected / xp.where(retained, singular, 1), 0)
    solution = (xp.swapaxes(right.conj(), -1, -2) @ scaled[..., None])[..., 0]
    residual = xp.abs((coefficients @ solution[..., None])[..., 0] - values)
    scale = (xp.abs(coefficients) @ xp.abs(solution)[..., None])[..., 0] + xp.abs(values)
    consistent = xp.all(xp.isfinite(scale) & (residual <= _RESIDUAL_FACTOR * relative * scale))
    return solution, full_rank, consistent


def validate_rectangular_status(full_rank: object, consistent: object) -> None:
    """Reject a non-unique solution or an inconsistent set of equalities."""
    if not full_rank:
        problem = "rank-deficient linear system: no unique solution"
        raise BiltLinearSolveError(problem)
    if not consistent:
        problem = "inconsistent linear constraints: residual exceeds numerical tolerance"
        raise BiltLinearSolveError(problem)


def numpy_solve_linear(
    matrix: object,
    rhs: object,
    *,
    batch_rank: int | None = None,
    layout: LinearLayout | None = None,
    values: tuple[object, ...] = (),
) -> np.ndarray | tuple[object, ...]:
    """Solve once with NumPy; do not form an explicit matrix inverse."""
    if layout is not None:
        matrix, rhs = assemble_joint(matrix, rhs, values, layout, xp=np)
    elif batch_rank is not None:
        matrix, rhs = assemble_pointwise(matrix, rhs, batch_rank, xp=np)
    coefficients = np.asarray(matrix)
    rhs_values = np.asarray(rhs)
    validate_linear_shapes(coefficients.shape, rhs_values.shape)
    validate_linear_inputs(coefficients, rhs_values)
    dtype = np.result_type(coefficients, rhs_values, np.float64)
    coefficients = coefficients.astype(dtype)
    rhs_values = rhs_values.astype(dtype)
    if coefficients.shape[-2] == coefficients.shape[-1]:
        solution = _numpy_square_solution(coefficients, rhs_values)
    else:
        solution = _numpy_rectangular_solution(coefficients, rhs_values)
    validate_linear_solution(coefficients, rhs_values, solution)
    return solution if layout is None else project_joint(solution, values, layout, xp=np)


def _numpy_square_solution(matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.solve(matrix, rhs[..., None])[..., 0]
    except np.linalg.LinAlgError as error:
        problem = "the matrix is singular"
        raise BiltLinearSolveError(problem) from error


def _numpy_rectangular_solution(matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    try:
        solution, full_rank, consistent = rectangular_solution(matrix, rhs, xp=np)
    except np.linalg.LinAlgError as error:
        problem = "rectangular linear decomposition failed"
        raise BiltLinearSolveError(problem) from error
    validate_rectangular_status(full_rank, consistent)
    return np.asarray(solution)
