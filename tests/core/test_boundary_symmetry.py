"""Exact equality properties on explicit independent coordinates."""

from fractions import Fraction

import pytest

from bilt.core._boundary_symmetry import verify_boundary_or_symmetry
from bilt.core._mathematical_properties import BoundaryValue, Symmetry
from bilt.symbolic._expressions import Expr


def test_kinetic_energy_boundary_value() -> None:
    m, v = Expr.symbol("m"), Expr.symbol("v")
    expression = (0.5 * m * v**2).tree
    result = verify_boundary_or_symmetry(expression, BoundaryValue("e", (("v", 0),), 0, ("m",)))
    assert result.status == "identical"


def test_boundary_retains_symbolic_residual() -> None:
    x, y = Expr.symbol("x"), Expr.symbol("y")
    result = verify_boundary_or_symmetry(
        (x**2 + y).tree, BoundaryValue("f", (("x", Fraction(1, 3)),), Fraction(1, 9), ("y",))
    )
    assert result.status == "different"
    assert result.residual is not None
    assert result.residual.coefficients == {("y",): Fraction(1)}


def test_exchange_is_simultaneous() -> None:
    x, y = Expr.symbol("x"), Expr.symbol("y")
    result = verify_boundary_or_symmetry((x**2 + y**2 + x * y).tree, Symmetry("f", ("x", "y")))
    assert result.status == "identical"
    result = verify_boundary_or_symmetry((x + 2 * y).tree, Symmetry("f", ("x", "y")))
    assert result.status == "different"
    assert result.residual is not None
    assert result.residual.coefficients == {("x",): Fraction(-1), ("y",): Fraction(1)}


def test_held_coordinates_and_singularities() -> None:
    x, y, z = Expr.symbol("x"), Expr.symbol("y"), Expr.symbol("z")
    assert verify_boundary_or_symmetry((z * (x + y)).tree, Symmetry("f", ("x", "y"))).status == "unknown"
    result = verify_boundary_or_symmetry((z * (x + y)).tree, Symmetry("f", ("x", "y"), ("z",)))
    assert result.status == "identical"
    result = verify_boundary_or_symmetry((1 / x).tree, BoundaryValue("f", (("x", 0),), 0))
    assert result.status == "unknown"


def test_invalid_boundary_roles_rejected() -> None:
    x = Expr.symbol("x")
    with pytest.raises(ValueError, match="distinct"):
        verify_boundary_or_symmetry(x.tree, BoundaryValue("f", (("x", 0), ("x", 1)), 0))
