import numpy as np
import pytest

from bilt import preview
from bilt._backend._linear_solve import numpy_solve_linear
from bilt.errors import BiltPreviewError
from bilt.verification import assess_linear_solution, capture_linear_solves


def test_preview_required() -> None:
    with pytest.raises(BiltPreviewError):
        assess_linear_solution([[1.0]], [1.0], [1.0])
    with pytest.raises(BiltPreviewError), capture_linear_solves():
        pytest.fail("Preview should be required")
    with preview("mathematical_verification"):
        assert assess_linear_solution([[1.0]], [1.0], [1.0]).systems[0].residual_inf == 0.0


def test_wrong_candidate_small_residual_large_condition() -> None:
    epsilon = 1e-8
    matrix = [[1.0, 1.0], [1.0, 1.0 + epsilon]]
    report = assess_linear_solution(matrix, [2.0, 2.0 + epsilon], [2.0, 0.0], preview=True).systems[0]
    assert report.residual_inf == pytest.approx(epsilon)
    assert report.backward_error_inf == pytest.approx(epsilon / (6.0 + 3.0 * epsilon), abs=1e-15)
    assert report.componentwise_backward_error == pytest.approx(epsilon / (4.0 + epsilon), abs=1e-15)
    assert report.condition_2_estimate is not None
    assert report.condition_2_estimate > 1e8  # noqa: PLR2004


def test_zero_system_and_singular_estimate() -> None:
    report = assess_linear_solution([[0.0]], [0.0], [0.0], preview=True).systems[0]
    assert report.residual_inf == 0.0
    assert report.backward_error_inf == 0.0
    assert report.componentwise_backward_error == 0.0
    assert report.condition_2_estimate == float("inf")


def test_batch_and_complex_candidates() -> None:
    matrices = np.array([[[1j]], [[2j]]])
    report = assess_linear_solution(matrices, [[1j], [2j]], [[1.0], [0.0]], preview=True)
    assert report.batch_shape == (2,)
    first, second = report.systems
    assert first.batch_index == (0,)
    assert second.batch_index == (1,)
    assert first.residual_inf == 0.0
    assert second.residual_inf == pytest.approx(2.0)
    assert second.componentwise_backward_error == pytest.approx(1.0)


def test_componentwise_error_invariant_to_row_scaling() -> None:
    matrix = np.array([[1.0, 2.0], [3.0, 4.0]])
    rhs = np.array([1.0, 2.0])
    solution = [0.0, 1.0]
    scales = np.array([1e-6, 1e6])
    original = assess_linear_solution(matrix, rhs, solution, preview=True).systems[0]
    scaled = assess_linear_solution(scales[:, None] * matrix, scales * rhs, solution, preview=True).systems[0]
    assert original.componentwise_backward_error == pytest.approx(scaled.componentwise_backward_error)


@pytest.mark.parametrize(
    ("matrix", "rhs", "solution"),
    (([[1.0, 2.0]], [1.0], [1.0]), ([[1.0]], [1.0], [1.0, 2.0]), ([[float("nan")]], [1.0], [1.0])),
)
def test_invalid_inputs(matrix: list, rhs: list, solution: list) -> None:
    with pytest.raises(ValueError, match=r"Expected nonempty|require finite"):
        assess_linear_solution(matrix, rhs, solution, preview=True)


def test_overflow_not_reported_as_zero_error() -> None:
    with pytest.raises(ValueError, match="overflowed"):
        assess_linear_solution([[1e308]], [1.0], [1e308], preview=True)


def test_capture_nested_and_restored_on_exception() -> None:
    with capture_linear_solves(preview=True) as outer:
        numpy_solve_linear([[1.0]], [1.0])
        with capture_linear_solves(preview=True) as inner:
            numpy_solve_linear([[2.0]], [1.0])
        msg = "stop"
        with pytest.raises(RuntimeError, match="stop"), capture_linear_solves(preview=True):
            raise RuntimeError(msg)
        numpy_solve_linear([[3.0]], [1.0])
    numpy_solve_linear([[4.0]], [1.0])
    assert len(outer) == 2  # noqa: PLR2004
    assert len(inner) == 1
