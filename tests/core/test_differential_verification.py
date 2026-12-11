"""Differential identities are external mathematical expectations."""

from fractions import Fraction
from typing import Annotated

import pytest

from bilt import Implementation, Interface, Quantity, equation, field, system
from bilt.core._differential_verification import verify_differential_identity
from bilt.core._mathematical_properties import DifferentialIdentity
from bilt.units.dimensions import ENERGY, LENGTH, MASS, TIME

Mass = Annotated[Quantity, MASS]
Velocity = Annotated[Quantity, LENGTH / TIME]
Energy = Annotated[Quantity, ENERGY]
Momentum = Annotated[Quantity, MASS * LENGTH / TIME]


@system
class Particle(metaclass=Interface):
    m: Mass = field()
    v: Velocity = field()
    e: Energy = field()
    p: Momentum = field()


@equation
def kinetic_energy(e: Energy, m: Mass, v: Velocity) -> bool:
    return e == 0.5 * m * v**2


@equation
def incorrect_energy(e: Energy, m: Mass, v: Velocity) -> bool:
    return e == m * v**2


@equation
def momentum(p: Momentum, m: Mass, v: Velocity) -> bool:
    return p == m * v


IDENTITY = DifferentialIdentity("e", "v", "p", ("m",))


def test_exact_energy_momentum_identity() -> None:
    result = verify_differential_identity(Implementation(Particle, [kinetic_energy, momentum]), IDENTITY)
    assert result.comparison.status == "identical"
    assert result.comparison.residual is not None
    assert result.comparison.residual.is_zero
    assert result.independent == frozenset({"m", "v"})
    assert result.source_equations == frozenset({"kinetic_energy", "momentum"})


def test_incorrect_coefficient_retains_formal_residual() -> None:
    result = verify_differential_identity(Implementation(Particle, [incorrect_energy, momentum]), IDENTITY)
    assert result.comparison.status == "different"
    assert result.comparison.residual is not None
    assert result.comparison.residual.coefficients == {("m", "v"): Fraction(1)}


def test_missing_boundary_is_unknown() -> None:
    result = verify_differential_identity(
        Implementation(Particle, [kinetic_energy, momentum]), DifferentialIdentity("e", "v", "p")
    )
    assert result.comparison.status == "unknown"
    assert result.comparison.reason


def test_dimensionally_invalid_property_is_rejected() -> None:
    with pytest.raises(ValueError, match="incompatible dimensions"):
        verify_differential_identity(
            Implementation(Particle, [kinetic_energy, momentum]), DifferentialIdentity("e", "v", "m")
        )


@equation
def singular_energy(e: Energy, m: Mass, v: Velocity) -> bool:
    return m * e == 0.5 * m**2 * v**2


def test_variable_coefficient_isolation_is_not_certified() -> None:
    result = verify_differential_identity(Implementation(Particle, [singular_energy, momentum]), IDENTITY)
    assert result.comparison.status == "unknown"
    assert result.comparison.reason
