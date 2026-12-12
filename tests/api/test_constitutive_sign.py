"""Constitutive convexity yields sufficient affine sign constraints."""

from fractions import Fraction
from typing import Annotated

from bilt import Implementation, Interface, Quantity, equation, field, system
from bilt.units.dimensions import DIMENSIONLESS
from bilt.verification import identify_constitutive
from bilt.verification.properties import Convexity

Scalar = Annotated[Quantity, DIMENSIONLESS]


@system
class Family(metaclass=Interface):
    a: Scalar = field()
    b: Scalar = field()
    v: Scalar = field()
    e: Scalar = field()


@equation
def polynomial(e: Scalar, a: Scalar, b: Scalar, v: Scalar) -> bool:
    return e == a * v**2 + b * v**3


def test_cubic_convexity_certificate() -> None:
    report = identify_constitutive(
        Implementation(Family, [polynomial]),
        (Convexity("e", ("v",)),),
        parameters=frozenset({"a", "b"}),
        independent=frozenset({"v"}),
        preview=True,
    )
    assert report.equality_solution is not None
    assert report.equality_solution.status == "underdetermined"
    [(_, constraints)] = report.sign_certificates
    assert tuple(item.requirement for item in constraints) == ("nonnegative", "zero")
    assert tuple(item.row for item in constraints) == (
        (Fraction(2), Fraction(), Fraction()),
        (Fraction(), Fraction(6), Fraction()),
    )
