"""Prototype coverage for inverse tensor contractions (issue #574)."""

import typing

import numpy as np
import pytest

from bilt import Implementation, Interface, Tensor, axis, domain, equation, field, system, tensor
from bilt.errors import BiltLinearSolveError

if typing.TYPE_CHECKING:
    from bilt._backend import Backend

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
