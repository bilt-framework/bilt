"""Deferred gradients preserve dependency intent during equation tracing."""

import typing

import pytest

from bilt import JAX_BACKEND, PYTHON_BACKEND, Implementation, Interface, Quantity, equation, field, grad, system
from bilt.errors import BiltDefinitionError, BiltEquationDimensionalityError
from bilt.symbolic._differential import DEFERRED_GRAD
from bilt.symbolic._expressions import symbol_expr
from bilt.symbolic._tree import symbol_tree
from bilt.units.dimensions import ENERGY, LENGTH, MASS, TIME
from bilt.units.units import joule, kilogram, meter, second

if typing.TYPE_CHECKING:
    from bilt._backend._base_backend import Backend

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


def test_missing_source_derivative_cannot_enter_implementation() -> None:
    with pytest.raises(BiltDefinitionError, match="No ordinary equation defines"):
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


@equation
def kinetic_energy(energy: Energy, mass: Mass, velocity: Velocity) -> bool:
    return energy == 0.5 * mass * velocity**2


@pytest.mark.parametrize("backend", (PYTHON_BACKEND, JAX_BACKEND), ids=("python", "jax"))
def test_momentum_from_separate_energy_equation(backend: Backend) -> None:
    mass = 2.0 * kilogram
    velocity = 3.0 * meter / second
    expected_momentum = 6.0 * kilogram * meter / second
    with backend, Implementation(Particle, [kinetic_energy, momentum]):
        particle = Particle(mass=mass, velocity=velocity)
        assert particle.energy == 9.0 * joule
        assert particle.momentum == expected_momentum
        assert Particle(mass=mass, momentum=expected_momentum).velocity == velocity


@system
class Chain(metaclass=Interface):
    x: float = field()
    scale: float = field()
    intermediate: float = field()
    energy: float = field()
    sensitivity: float = field()


@equation
def intermediate(intermediate: float, x: float, scale: float) -> bool:
    return intermediate == scale * x


@equation
def energy(energy: float, intermediate: float) -> bool:
    return energy == intermediate**2


@equation
def sensitivity(sensitivity: float, energy: float, x: float, scale: float) -> bool:
    return sensitivity == grad(energy, wrt=x, independent=(x, scale), preview=True)


@pytest.mark.parametrize("backend", (PYTHON_BACKEND, JAX_BACKEND), ids=("python", "jax"))
def test_chain_derivative_follows_intermediate_dependencies(backend: Backend) -> None:
    with backend, Implementation(Chain, [intermediate, energy, sensitivity]):
        assert Chain(x=3.0, scale=2.0).sensitivity == pytest.approx(24.0)


@equation
def composite(sensitivity: float, energy: float, x: float, scale: float) -> bool:
    return sensitivity == grad(energy + x, wrt=x, independent=(x, scale), preview=True)


def test_composite_expression_does_not_ignore_hidden_dependencies() -> None:
    with Implementation(Chain, [intermediate, energy, composite]):
        assert Chain(x=3.0, scale=2.0).sensitivity == pytest.approx(25.0)


@equation
def held_intermediate(sensitivity: float, energy: float, intermediate: float, x: float) -> bool:
    return sensitivity == grad(energy, wrt=x, independent=(x, intermediate), preview=True)


def test_holding_intermediate_constant_changes_derivative() -> None:
    with Implementation(Chain, [intermediate, energy, held_intermediate]):
        assert Chain(x=3.0, scale=2.0).sensitivity == pytest.approx(0.0)


def test_missing_independent_boundary_fails_without_guessing() -> None:
    @equation
    def incomplete(sensitivity: float, energy: float, x: float) -> bool:
        return sensitivity == grad(energy, wrt=x, independent=(x,), preview=True)

    with pytest.raises(BiltDefinitionError, match="Cannot resolve deferred gradient"):
        Implementation(Chain, [intermediate, energy, incomplete])


@equation
def competing_energy(energy: float, intermediate: float) -> bool:
    return energy == 2 * intermediate**2


def test_overconstrained_source_is_not_silently_selected() -> None:
    with pytest.raises(BiltDefinitionError, match="Overconstrained"):
        Implementation(Chain, [intermediate, energy, competing_energy, sensitivity])


def test_derivative_equation_cannot_define_its_own_source() -> None:
    @equation
    def self_referential(energy: float, x: float) -> bool:
        return energy == grad(energy, wrt=x, independent=(x,), preview=True)

    with pytest.raises(BiltDefinitionError, match="No ordinary equation defines"):
        Implementation(Chain, [self_referential])
