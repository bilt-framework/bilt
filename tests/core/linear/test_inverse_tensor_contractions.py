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


@pytest.mark.parametrize("rows", (1, 3))
def test_rectangular_contraction_is_not_implicitly_approximated(backend: Backend, rows: int) -> None:
    coefficients = tensor(np.ones((rows, 2)), over=(SPECIES, REACTION))
    changes = tensor(np.ones(rows), over=SPECIES)
    with (
        backend,
        Implementation(Balance, [balance]),
        pytest.raises(BiltLinearSolveError, match="scalar equations"),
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
        result = Balance(coefficients=coefficients, changes=changes).extents
        np.asarray(result.values)
