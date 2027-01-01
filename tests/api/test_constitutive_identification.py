"""Constitutive identification reuses parameterised dimensioned model equations."""

from fractions import Fraction
from typing import Annotated

import pytest

from bilt import Implementation, Interface, Quantity, equation, field, preview, system
from bilt.errors import BiltPreviewError
from bilt.units.dimensions import DIMENSIONLESS, ENERGY, LENGTH, MASS, TIME
from bilt.verification import assess_property_independence, identify_constitutive
from bilt.verification.properties import BoundaryValue, DifferentialIdentity, NonNegative

Coefficient = Annotated[Quantity, DIMENSIONLESS]
Mass = Annotated[Quantity, MASS]
Velocity = Annotated[Quantity, LENGTH / TIME]
KineticEnergy = Annotated[Quantity, ENERGY]
Momentum = Annotated[Quantity, MASS * LENGTH / TIME]


@system
class Particle(metaclass=Interface):
    m: Mass = field()
    v: Velocity = field()
    a: Coefficient = field()
    b: Coefficient = field()
    e: KineticEnergy = field()
    p: Momentum = field()


@equation
def energy(e: KineticEnergy, a: Coefficient, m: Mass, v: Velocity) -> bool:
    return e == a * m * v**2


@equation
def momentum(p: Momentum, b: Coefficient, m: Mass, v: Velocity) -> bool:
    return p == b * m * v


PARAMETERS = frozenset({"a", "b"})
STATE = frozenset({"m", "v"})
IDENTITY = DifferentialIdentity("e", "v", "p", ("m",))
AT_REST = BoundaryValue("e", (("v", 0),), 0, ("m",))
INERTIA = DifferentialIdentity("p", "v", "m", ("m",))


def test_missing_law_leaves_one_coefficient_free() -> None:
    inequality = NonNegative("e")
    report = identify_constitutive(
        Implementation(Particle, [energy, momentum]),
        (IDENTITY, AT_REST, inequality),
        parameters=PARAMETERS,
        independent=STATE,
        assumptions={"m": "nonnegative"},
        preview=True,
    )
    solution = report.equality_solution
    assert solution is not None
    assert solution.status == "underdetermined"
    assert solution.parameters == ("a", "b")
    assert solution.directions == ((Fraction(1), Fraction(2)),)
    assert report.checked_properties == (IDENTITY, AT_REST)
    assert not report.unchecked_properties
    [(property_, conditions)] = report.sign_certificates
    assert property_ == inequality
    [condition] = conditions
    assert condition.requirement == "nonnegative"
    assert condition.row == (Fraction(1), Fraction(), Fraction())


def test_inertia_law_identifies_newtonian_coefficients() -> None:
    with preview("mathematical_verification"):
        report = identify_constitutive(
            Implementation(Particle, [energy, momentum]),
            (IDENTITY, AT_REST, INERTIA),
            parameters=PARAMETERS,
            independent=STATE,
        )
    solution = report.equality_solution
    assert solution is not None
    assert solution.status == "identified"
    assert solution.particular == (Fraction(1, 2), Fraction(1))
    assert solution.degrees_of_freedom == 0
    independence = assess_property_independence(report, preview=True)
    assert tuple(item.rank_gain for item in independence.contributions) == (1, 0, 1)
    assert independence.minimal_subset == (0, 2)


def test_preview_required() -> None:
    with pytest.raises(BiltPreviewError, match="mathematical_verification"):
        identify_constitutive(
            Implementation(Particle, [energy, momentum]), (IDENTITY,), parameters=PARAMETERS, independent=STATE
        )


@equation
def nonlinear_momentum(p: Momentum, b: Coefficient, m: Mass, v: Velocity) -> bool:
    return p == b**2 * m * v


def test_nonlinear_coefficient_family_remains_unsupported() -> None:
    report = identify_constitutive(
        Implementation(Particle, [energy, nonlinear_momentum]),
        (IDENTITY, INERTIA),
        parameters=PARAMETERS,
        independent=STATE,
        preview=True,
    )
    assert report.equality_solution is None
    assert report.reason is not None
    assert "nonlinear" in report.reason
