"""Local admissibility requires an equation identity, not just a feasible point."""

from fractions import Fraction
from typing import Annotated

from bilt import Implementation, Interface, Quantity, equation, field, system
from bilt.core._local_admissibility import certify_local_coordinate
from bilt.core._point_admissibility import assess_exact_point
from bilt.units import meter
from bilt.units.dimensions import LENGTH

Length = Annotated[Quantity, LENGTH]


@system
class Link(metaclass=Interface):
    x: Length = field()
    y: Length = field()
    z: Length = field()


@equation
def output(x: Length, y: Length, z: Length) -> bool:
    return z == x + y


@equation
def fixed_x(x: Length) -> bool:
    return x == 0.0 * meter


def test_free_slice_is_certified() -> None:
    model = Implementation(Link, [output])
    result = certify_local_coordinate(model, {"x": 2, "y": 3}, varying="x", assumptions={"x": "nonnegative"})
    assert result.status == "certified"
    assert result.radius == Fraction(1)
    assert tuple(name for name, _ in result.residuals) == ("output",)
    assert all(residual.is_zero for _, residual in result.residuals)


def test_sign_boundary_is_not_two_sided() -> None:
    model = Implementation(Link, [output])
    result = certify_local_coordinate(model, {"x": 0, "y": 3}, varying="x", assumptions={"x": "nonnegative"})
    assert result.status == "unknown"
    assert result.radius is None


def test_fixed_coordinate_is_not_free_to_vary() -> None:
    model = Implementation(Link, [output, fixed_x])
    point = {"x": 0, "y": 3, "z": 3}
    assert assess_exact_point(model, point, assumptions={}).status == "admissible"
    result = certify_local_coordinate(model, point, varying="x", assumptions={})
    assert result.status == "unknown"
    assert result.radius is None


def test_fixed_zero_sign_coordinate_does_not_block_other_variation() -> None:
    model = Implementation(Link, [output])
    result = certify_local_coordinate(model, {"x": 0, "y": 3}, varying="y", assumptions={"x": "nonnegative"})
    assert result.status == "certified"
