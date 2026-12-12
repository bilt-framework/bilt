"""Semantic physical theory identification retains applicability and binding evidence."""

from fractions import Fraction
from typing import Annotated

from bilt import Implementation, Interface, Quantity, equation, field, system
from bilt.physics.mechanics import (
    MASS_KIND,
    MOMENTUM,
    VELOCITY,
    KineticEnergy,
    Mass,
    Momentum,
    Velocity,
    newtonian_mechanics,
)
from bilt.units.dimensions import DIMENSIONLESS
from bilt.verification import identify_theory
from bilt.verification.properties import DifferentialIdentity, PhysicalTheory

Coefficient = Annotated[Quantity, DIMENSIONLESS]


@system
class Particle(metaclass=Interface):
    mass: Mass = field()
    speed: Velocity = field()
    energy: KineticEnergy = field()
    momentum: Momentum = field()
    a: Coefficient = field()
    b: Coefficient = field()


@equation
def kinetic(energy: KineticEnergy, mass: Mass, speed: Velocity, a: Coefficient) -> bool:
    return energy == a * mass * speed**2


@equation
def impulse(momentum: Momentum, mass: Mass, speed: Velocity, b: Coefficient) -> bool:
    return momentum == b * mass * speed


SCOPE = frozenset({"mass", "speed", "energy", "momentum"})
STATE = frozenset({"mass", "speed"})
PARAMETERS = frozenset({"a", "b"})
ASSERTIONS = {condition.key: True for condition in newtonian_mechanics.conditions}


def test_semantic_newtonian_family() -> None:
    report = identify_theory(
        Implementation(Particle, [kinetic, impulse]),
        theory=newtonian_mechanics,
        scope=SCOPE,
        independent=STATE,
        parameters=PARAMETERS,
        assertions=ASSERTIONS,
        preview=True,
    )
    assert report.binding.status == "applicable"
    identification = report.identification
    assert identification is not None
    solution = identification.equality_solution
    assert solution is not None
    assert solution.status == "underdetermined"
    assert solution.directions == ((Fraction(1), Fraction(2)),)
    assert identification.assumptions == (("mass", "nonnegative"),)
    assert not identification.unchecked_properties
    assert len(identification.sign_certificates) == 3  # noqa: PLR2004


def test_semantic_inertia_law_identifies_coefficients() -> None:
    theory = PhysicalTheory(
        "Newtonian mechanics with inertia calibration",
        (*newtonian_mechanics.properties, DifferentialIdentity(MOMENTUM, VELOCITY, MASS_KIND, (MASS_KIND,))),
        newtonian_mechanics.conditions,
        newtonian_mechanics.assumptions,
    )
    report = identify_theory(
        Implementation(Particle, [kinetic, impulse]),
        theory=theory,
        scope=SCOPE,
        independent=STATE,
        parameters=PARAMETERS,
        assertions=ASSERTIONS,
        preview=True,
    )
    identification = report.identification
    assert identification is not None
    solution = identification.equality_solution
    assert solution is not None
    assert solution.status == "identified"
    assert solution.particular == (Fraction(1, 2), Fraction(1))


def test_unconfirmed_context_is_not_analysed() -> None:
    report = identify_theory(
        Implementation(Particle, [kinetic, impulse]),
        theory=newtonian_mechanics,
        scope=SCOPE,
        independent=STATE,
        parameters=PARAMETERS,
        assertions={},
        preview=True,
    )
    assert report.binding.status == "unknown"
    assert report.identification is None


def test_missing_role_is_not_analysed_as_complete() -> None:
    report = identify_theory(
        Implementation(Particle, [kinetic, impulse]),
        theory=newtonian_mechanics,
        scope=SCOPE - {"momentum"},
        independent=STATE,
        parameters=PARAMETERS,
        assertions=ASSERTIONS,
        preview=True,
    )
    assert report.identification is None
    assert any(match.status == "missing" for match in report.binding.properties)
