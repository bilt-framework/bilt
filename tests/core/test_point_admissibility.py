"""Exact point reconstruction must check all equations, not just a target."""

from fractions import Fraction
from typing import Annotated

from bilt import Implementation, Interface, Quantity, equation, field, system
from bilt.core._point_admissibility import assess_exact_point
from bilt.units.dimensions import ENERGY, LENGTH, MASS, TIME

Mass = Annotated[Quantity, MASS]
Velocity = Annotated[Quantity, LENGTH / TIME]
Energy = Annotated[Quantity, ENERGY]


@system
class Particle(metaclass=Interface):
    m: Mass = field()
    v: Velocity = field()
    e: Energy = field()


@equation
def wrong_energy(e: Energy, m: Mass, v: Velocity) -> bool:
    return e == -0.5 * m * v**2


def test_wrong_energy_is_a_feasible_model_point() -> None:
    result = assess_exact_point(
        Implementation(Particle, [wrong_energy]), {"m": 2, "v": 3}, assumptions={"m": "nonnegative"}
    )
    assert result.status == "admissible"
    assert dict(result.values)["e"] == Fraction(-9)
    assert result.residuals == (("wrong_energy", Fraction(0)),)


def test_supplied_inconsistent_dependent_value_is_rejected() -> None:
    result = assess_exact_point(
        Implementation(Particle, [wrong_energy]), {"m": 2, "v": 3, "e": 9}, assumptions={"m": "nonnegative"}
    )
    assert result.status == "inadmissible"
    assert result.residuals == (("wrong_energy", Fraction(18)),)


def test_sign_violation_rejected_before_reconstruction() -> None:
    result = assess_exact_point(
        Implementation(Particle, [wrong_energy]), {"m": -2, "v": 3}, assumptions={"m": "nonnegative"}
    )
    assert result.status == "inadmissible"
    assert result.reason


def test_missing_coordinate_is_unknown() -> None:
    result = assess_exact_point(Implementation(Particle, [wrong_energy]), {"m": 2}, assumptions={})
    assert result.status == "unknown"
    assert result.reason


@equation
def singular(e: Energy, m: Mass, v: Velocity) -> bool:
    return m * e == m**2 * v**2


def test_singular_isolation_is_not_certified() -> None:
    result = assess_exact_point(Implementation(Particle, [singular]), {"m": 0, "v": 3}, assumptions={})
    assert result.status == "unknown"
