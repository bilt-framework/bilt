"""Prototype coverage for inverse tensor contractions (issue #574)."""

import typing

import numpy as np
import pytest

from bilt import Implementation, Interface, Tensor, axis, domain, equation, field, system, tensor
from bilt.errors import BiltAnalysisError, BiltLinearSolveError

if typing.TYPE_CHECKING:
    from bilt._backend import Backend
    from bilt.core._equation import BasicEquation

SPECIES = axis("species")
REACTION = axis("reaction")
Extents = typing.Annotated[Tensor, domain(REACTION)]


@system
class Balance(metaclass=Interface):
    changes: Tensor = field()
    coefficients: Tensor = field()
    extents: Tensor = field()


@equation
def balance(changes: Tensor, coefficients: Tensor, extents: Extents) -> bool:
    return changes == (coefficients * extents).sum(REACTION)


def test_inverse_contraction(backend: Backend, analyser_factory: object) -> None:
    _ = analyser_factory
    coefficients = tensor([[2.0, 1.0], [1.0, 3.0]], over=(SPECIES, REACTION))
    with backend, Implementation(Balance, [balance]):
        changes = Balance(coefficients=coefficients, extents=tensor([4.0, 5.0], over=REACTION)).changes
        result = Balance(coefficients=coefficients, changes=changes).extents

    assert changes.domain == domain(SPECIES)
    np.testing.assert_allclose(changes.values, [13.0, 19.0], rtol=1e-5)
    assert result.domain == domain(REACTION)
    np.testing.assert_allclose(result.values, [4.0, 5.0], rtol=1e-5)


def test_underdetermined_contraction_is_rejected(backend: Backend) -> None:
    coefficients = tensor([[1.0, 1.0]], over=(SPECIES, REACTION))
    changes = tensor([1.0], over=SPECIES)
    with (
        backend,
        Implementation(Balance, [balance]),
        pytest.raises(BiltLinearSolveError, match="underdetermined"),
    ):
        _ = Balance(coefficients=coefficients, changes=changes).extents


def test_rank_deficient_contraction_is_rejected(backend: Backend) -> None:
    coefficients = tensor([[1.0, 1.0], [1.0, 1.0]], over=(SPECIES, REACTION))
    changes = tensor([2.0, 3.0], over=SPECIES)
    with (
        backend,
        Implementation(Balance, [balance]),
        pytest.raises((BiltLinearSolveError, RuntimeError), match="singular"),
    ):
        np.asarray(Balance(coefficients=coefficients, changes=changes).extents.values)


def test_overdetermined_contraction_has_unique_exact_solution(backend: Backend) -> None:
    coefficients = tensor([[2.0, 1.0], [1.0, 3.0], [-3.0, 2.0]], over=(SPECIES, REACTION))
    with backend, Implementation(Balance, [balance]):
        changes = Balance(coefficients=coefficients, extents=tensor([4.0, 5.0], over=REACTION)).changes
        result = Balance(coefficients=coefficients, changes=changes).extents

    assert result.domain == domain(REACTION)
    np.testing.assert_allclose(changes.values, [13.0, 19.0, -2.0], rtol=1e-5)
    np.testing.assert_allclose(result.values, [4.0, 5.0], rtol=1e-5)


@pytest.mark.parametrize(
    ("matrix", "rhs", "message"),
    (
        ([[2.0, 1.0], [1.0, 3.0], [-3.0, 2.0]], [13.0, 19.0, -1.0], "inconsistent"),
        ([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]], [2.0, 4.0, 6.0], "rank-deficient"),
        ([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]], [2.0, 4.0, 7.0], "rank-deficient"),
    ),
)
def test_invalid_overdetermined_contractions(
    backend: Backend, matrix: list[list[float]], rhs: list[float], message: str
) -> None:
    coefficients = tensor(matrix, over=(SPECIES, REACTION))
    changes = tensor(rhs, over=SPECIES)
    with (
        backend,
        Implementation(Balance, [balance]),
        pytest.raises((BiltLinearSolveError, RuntimeError), match=message),
    ):
        np.asarray(Balance(coefficients=coefficients, changes=changes).extents.values)


BATCH = axis("batch")
BatchedExtents = typing.Annotated[Tensor, domain(BATCH, REACTION)]


@equation
def inferred_balance(changes: Tensor, coefficients: Tensor, extents: Tensor) -> bool:
    return changes == (coefficients * extents).sum(REACTION)


@equation
def reversed_balance(changes: Tensor, coefficients: Tensor, extents: Tensor) -> bool:
    return (extents * coefficients).sum(REACTION) == changes


@equation
def batched_balance(changes: Tensor, coefficients: Tensor, extents: BatchedExtents) -> bool:
    return changes == (coefficients * extents).sum(REACTION)


@pytest.mark.parametrize("relation", (inferred_balance, reversed_balance))
@pytest.mark.parametrize("rows", (2, 3))
@pytest.mark.parametrize("transpose", (False, True))
def test_matrix_contraction_infers_unknown_axis(
    backend: Backend, relation: BasicEquation, rows: int, transpose: bool
) -> None:
    matrix = np.array([[2.0, 1.0], [1.0, 3.0], [-3.0, 2.0]])[:rows]
    values = np.array([4.0, 5.0])
    coefficients = tensor(
        matrix.T if transpose else matrix, over=(REACTION, SPECIES) if transpose else (SPECIES, REACTION)
    )
    changes = tensor(matrix @ values, over=SPECIES)
    with backend, Implementation(Balance, [relation]):
        result = Balance(coefficients=coefficients, changes=changes).extents

    assert result.domain == domain(REACTION)
    np.testing.assert_allclose(result.values, values, rtol=1e-5)


def test_inferred_contraction_does_not_choose_batch_axes(backend: Backend) -> None:
    matrix = np.array([[[2.0, 1.0], [1.0, 3.0]], [[3.0, 1.0], [1.0, 2.0]]])
    coefficients = tensor(matrix, over=(BATCH, SPECIES, REACTION))
    changes = tensor([[13.0, 19.0], [23.0, 16.0]], over=(BATCH, SPECIES))
    with (
        backend,
        Implementation(Balance, [inferred_balance]),
        pytest.raises(BiltAnalysisError, match="Domain hint"),
    ):
        _ = Balance(coefficients=coefficients, changes=changes).extents

    with backend, Implementation(Balance, [batched_balance]):
        result = Balance(coefficients=coefficients, changes=changes).extents

    assert set(result.domain.axes) == {BATCH, REACTION}
    np.testing.assert_allclose(result.values, [[4.0, 5.0], [6.0, 5.0]], rtol=1e-5)
