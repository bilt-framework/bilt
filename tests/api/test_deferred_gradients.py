"""Deferred gradients preserve dependency intent during equation tracing."""

import typing

import pytest

from bilt import Implementation, Interface, Quantity, equation, field, grad, system
from bilt.errors import BiltDefinitionError, BiltEquationDimensionalityError
from bilt.symbolic._differential import DEFERRED_GRAD
from bilt.symbolic._expressions import symbol_expr
from bilt.symbolic._tree import symbol_tree
from bilt.units.dimensions import ENERGY, LENGTH, MASS, TIME

Mass = typing.Annotated[Quantity, MASS]
Velocity = typing.Annotated[Quantity, LENGTH / TIME]
Energy = typing.Annotated[Quantity, ENERGY]
Momentum = typing.Annotated[Quantity, MASS * LENGTH / TIME]


@system
class Particle(metaclass=Interface):
    mass: Mass = field()
    velocity: Velocity = field()
    energy: Energy = field()
    momentum: Momentum = field()


@equation
def momentum(momentum: Momentum, energy: Energy, velocity: Velocity, mass: Mass) -> bool:
    return momentum == grad(energy, wrt=velocity, independent=(mass, velocity), preview=True)


def test_deferred_gradient_preserves_expression_selector_and_boundary() -> None:
    node = momentum.__bilt_equation_tree__.right
    assert node.head is DEFERRED_GRAD
    assert node.args == tuple(symbol_tree(name) for name in ("energy", "velocity", "mass", "velocity"))


def test_unresolved_derivative_cannot_enter_implementation() -> None:
    with pytest.raises(BiltDefinitionError, match="unresolved deferred gradient"):
        Implementation(Particle, [momentum])


def test_deferred_gradient_has_derivative_dimensions() -> None:
    with pytest.raises(BiltEquationDimensionalityError):

        @equation
        def wrong_dimension(energy: Energy, velocity: Velocity, mass: Mass, result: Energy) -> bool:
            return result == grad(energy, wrt=velocity, independent=(mass, velocity), preview=True)


def test_explicit_boundary_requires_selector_and_unique_symbols() -> None:
    x, y = symbol_expr("x"), symbol_expr("y")
    with pytest.raises(ValueError, match="include every"):
        grad(y, wrt=x, independent=(y,), preview=True)
    with pytest.raises(ValueError, match="duplicate"):
        grad(y, wrt=x, independent=(x, x), preview=True)
    with pytest.raises(ValueError, match="at least one"):
        grad(y, wrt=x, independent=(), preview=True)
    assert grad(y, wrt=x, preview=True).tree.head.value == 0
