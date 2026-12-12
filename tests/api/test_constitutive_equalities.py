"""Conservation and coordinate exchange constrain constitutive families."""

from fractions import Fraction
from typing import Annotated

import pytest

from bilt import Implementation, Interface, Quantity, equation, field, system
from bilt.units.dimensions import DIMENSIONLESS, LENGTH
from bilt.verification import identify_constitutive
from bilt.verification.properties import Conservation, Symmetry

Coefficient = Annotated[Quantity, DIMENSIONLESS]
Length = Annotated[Quantity, LENGTH]


@system
class Family(metaclass=Interface):
    a: Coefficient = field()
    b: Coefficient = field()
    x: Length = field()
    y: Length = field()
    z: Length = field()


@equation
def output(a: Coefficient, b: Coefficient, x: Length, y: Length, z: Length) -> bool:
    return z == a * x + b * y


PARAMETERS = frozenset({"a", "b"})
STATE = frozenset({"x", "y"})


def test_exchange_identifies_ratio() -> None:
    report = identify_constitutive(
        Implementation(Family, [output]),
        (Symmetry("z", ("x", "y")),),
        parameters=PARAMETERS,
        independent=STATE,
        preview=True,
    )
    solution = report.equality_solution
    assert solution is not None
    assert solution.status == "underdetermined"
    assert solution.directions == ((Fraction(1), Fraction(1)),)


def test_conservation_identifies_both_coefficients() -> None:
    report = identify_constitutive(
        Implementation(Family, [output]),
        (Conservation((("z", 1), ("x", -1), ("y", -1))),),
        parameters=PARAMETERS,
        independent=STATE,
        preview=True,
    )
    solution = report.equality_solution
    assert solution is not None
    assert solution.status == "identified"
    assert solution.particular == (Fraction(1), Fraction(1))


def test_conservation_rejects_mixed_dimensions() -> None:
    with pytest.raises(ValueError, match="homogeneous"):
        identify_constitutive(
            Implementation(Family, [output]),
            (Conservation((("z", 1), ("a", -1))),),
            parameters=PARAMETERS,
            independent=STATE,
            preview=True,
        )
