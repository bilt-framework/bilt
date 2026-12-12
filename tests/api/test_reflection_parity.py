"""Reflection parity of scalar model quantities."""

from typing import Annotated

from bilt import Implementation, Interface, Quantity, equation, field, system
from bilt.units.dimensions import DIMENSIONLESS
from bilt.verification import verify_properties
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
