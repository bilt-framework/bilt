"""Coefficient regions combine equality solutions with sufficient inequalities."""

from fractions import Fraction
from typing import Annotated

from bilt import Implementation, Interface, Quantity, equation, field, system
from bilt.units.dimensions import DIMENSIONLESS
from bilt.verification import assess_coefficient_region, identify_constitutive
from bilt.verification.properties import BoundaryValue, Bounds, NonNegative

Scalar = Annotated[Quantity, DIMENSIONLESS]


@system
class Family(metaclass=Interface):
    a: Scalar = field()
    b: Scalar = field()
    x: Scalar = field()
    y: Scalar = field()
    z: Scalar = field()
    total: Scalar = field()


@equation
def first(y: Scalar, a: Scalar, x: Scalar) -> bool:
    return y == a * x


@equation
def second(z: Scalar, b: Scalar, x: Scalar) -> bool:
    return z == b * x


@equation
def combined(total: Scalar, y: Scalar, z: Scalar) -> bool:
    return total == y + z


NORMALISE = BoundaryValue("total", (("x", 1),), 1)


def test_segment_bounds() -> None:
    report = identify_constitutive(
        Implementation(Family, [first, second, combined]),
        (NORMALISE, NonNegative("y"), NonNegative("z")),
        parameters=frozenset({"a", "b"}),
        independent=frozenset({"x"}),
        assumptions={"x": "nonnegative"},
        preview=True,
    )
    region = assess_coefficient_region(report, preview=True)
    assert region.status == "feasible"
    assert not region.unique
    assert tuple((bound.lower, bound.upper) for bound in region.bounds) == (
        (Fraction(), Fraction(1)),
        (Fraction(), Fraction(1)),
    )


def test_certificate_infeasibility_not_equality_inconsistency() -> None:
    report = identify_constitutive(
        Implementation(Family, [first, second, combined]),
        (NORMALISE, Bounds("y", upper=0), Bounds("z", upper=0)),
        parameters=frozenset({"a", "b"}),
        independent=frozenset({"x"}),
        assumptions={"x": "nonnegative"},
        preview=True,
    )
    region = assess_coefficient_region(report, preview=True)
    assert region.status == "certificate_infeasible"


def test_unique_certificate_point() -> None:
    report = identify_constitutive(
        Implementation(Family, [first, second, combined]),
        (NORMALISE, Bounds("y", upper=0), NonNegative("y"), NonNegative("z")),
        parameters=frozenset({"a", "b"}),
        independent=frozenset({"x"}),
        assumptions={"x": "nonnegative"},
        preview=True,
    )
    region = assess_coefficient_region(report, preview=True)
    assert region.unique
    assert tuple(bound.lower for bound in region.bounds) == (Fraction(), Fraction(1))
