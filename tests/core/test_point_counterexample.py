"""Pointwise counterexamples independently check feasibility and law residuals."""

from fractions import Fraction
from typing import Annotated

from bilt import Implementation, Interface, Quantity, equation, field, system
from bilt.core._mathematical_properties import BoundaryValue, NonNegative, Symmetry
from bilt.core._point_counterexample import validate_point_counterexample
from bilt.core._property_verification import verify_bound_property
from bilt.units.dimensions import LENGTH

Length = Annotated[Quantity, LENGTH]


@system
class Link(metaclass=Interface):
    x: Length = field()
    y: Length = field()
    z: Length = field()


@equation
def asymmetric(x: Length, y: Length, z: Length) -> bool:
    return z == x - 2 * y


BOUNDARY = frozenset({"x", "y"})


def test_pointwise_violation_is_recomputed() -> None:
    model = Implementation(Link, [asymmetric])
    verification = verify_bound_property(model, NonNegative("z"), independent=BOUNDARY, assumptions={})
    result = validate_point_counterexample(model, verification, {"x": 2, "y": 3})
    assert result.status == "violated"
    assert result.point is not None
    assert dict(result.point.values)["z"] == Fraction(-4)
    assert result.residual == Fraction(-4)
    assert validate_point_counterexample(model, verification, {"x": 4, "y": 1}).status == "not_violated"


def test_exchange_requires_two_feasible_points() -> None:
    model = Implementation(Link, [asymmetric])
    verification = verify_bound_property(model, Symmetry("z", ("x", "y")), independent=BOUNDARY, assumptions={})
    result = validate_point_counterexample(model, verification, {"x": 2, "y": 3})
    assert result.status == "violated"
    assert result.point is not None
    assert result.exchanged is not None
    assert result.point.status == result.exchanged.status == "admissible"
    assert result.residual == Fraction(-3)


def test_exchange_violating_sign_assumption_is_not_validated() -> None:
    model = Implementation(Link, [asymmetric])
    verification = verify_bound_property(
        model, Symmetry("z", ("x", "y")), independent=BOUNDARY, assumptions={"x": "nonnegative"}
    )
    result = validate_point_counterexample(model, verification, {"x": 1, "y": -1})
    assert result.status == "unknown"
    assert result.exchanged is not None
    assert result.exchanged.status == "inadmissible"


def test_boundary_candidate_must_have_prescribed_coordinate() -> None:
    model = Implementation(Link, [asymmetric])
    verification = verify_bound_property(
        model, BoundaryValue("z", (("x", 0),), 0, ("y",)), independent=BOUNDARY, assumptions={}
    )
    result = validate_point_counterexample(model, verification, {"x": 1, "y": 2})
    assert result.status == "unknown"
    result = validate_point_counterexample(model, verification, {"x": 0, "y": 2})
    assert result.status == "violated"
    assert result.residual == Fraction(-4)
