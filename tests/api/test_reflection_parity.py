"""Reflection parity of scalar model quantities."""

from fractions import Fraction
from typing import Annotated

from bilt import Implementation, Interface, Quantity, equation, field, system
from bilt.units.dimensions import DIMENSIONLESS
from bilt.verification import PointCounterexample, identify_constitutive, verify_properties
from bilt.verification.properties import Even, Odd

Scalar = Annotated[Quantity, DIMENSIONLESS]


@system
class Response(metaclass=Interface):
    x: Scalar = field()
    y: Scalar = field()


@equation
def quadratic(y: Scalar, x: Scalar) -> bool:
    return y == x**2


@equation
def linear(y: Scalar, x: Scalar) -> bool:
    return y == x


def test_even_and_odd_properties() -> None:
    properties = (Even("y", "x"), Odd("y", "x"))
    for relation, expected in ((quadratic, ("proven", "different")), (linear, ("different", "proven"))):
        report = verify_properties(
            Implementation(Response, [relation]), properties, independent=frozenset({"x"}), preview=True
        )
        assert tuple(result.status for result in report.results) == expected


def test_one_sided_domain_remains_unknown() -> None:
    report = verify_properties(
        Implementation(Response, [quadratic]),
        (Even("y", "x"),),
        independent=frozenset({"x"}),
        assumptions={"x": "nonnegative"},
        preview=True,
    )
    assert report.results[0].status == "unknown"


def test_validated_reflection_counterexample() -> None:
    report = verify_properties(
        Implementation(Response, [linear]),
        (Even("y", "x"),),
        independent=frozenset({"x"}),
        preview=True,
        counterexamples=True,
    )
    result = report.results[0]
    assert result.status == "disproven"
    assert result.counterexample is not None
    validation = result.counterexample.validation
    assert isinstance(validation, PointCounterexample)
    assert validation.point is not None
    assert validation.reflected is not None
    assert validation.point.status == validation.reflected.status == "admissible"
    assert dict(validation.point.coordinates)["x"] == -dict(validation.reflected.coordinates)["x"]
    assert validation.residual


@system
class Family(metaclass=Interface):
    x: Scalar = field()
    y: Scalar = field()
    a: Scalar = field()
    b: Scalar = field()


@equation
def mixed(y: Scalar, x: Scalar, a: Scalar, b: Scalar) -> bool:
    return y == a * x + b * x**2


def test_even_parity_removes_odd_coefficient() -> None:
    report = identify_constitutive(
        Implementation(Family, [mixed]),
        (Even("y", "x"),),
        parameters=frozenset({"a", "b"}),
        independent=frozenset({"x"}),
        preview=True,
    )
    solution = report.equality_solution
    assert solution is not None
    assert solution.status == "underdetermined"
    assert solution.directions == ((Fraction(), Fraction(1)),)


def test_odd_parity_removes_even_coefficient() -> None:
    report = identify_constitutive(
        Implementation(Family, [mixed]),
        (Odd("y", "x"),),
        parameters=frozenset({"a", "b"}),
        independent=frozenset({"x"}),
        preview=True,
    )
    solution = report.equality_solution
    assert solution is not None
    assert solution.directions == ((Fraction(1), Fraction()),)


def test_one_sided_parity_is_unchecked() -> None:
    property_ = Even("y", "x")
    report = identify_constitutive(
        Implementation(Family, [mixed]),
        (property_,),
        parameters=frozenset({"a", "b"}),
        independent=frozenset({"x"}),
        assumptions={"x": "nonnegative"},
        preview=True,
    )
    assert report.unchecked_properties == (property_,)
    assert report.equality_solution is not None
    assert report.equality_solution.directions == ((Fraction(1), Fraction()), (Fraction(), Fraction(1)))
