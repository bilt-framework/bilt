"""Boundary substitution retains exact rational coefficients and free variables."""

from fractions import Fraction

from bilt.symbolic._algebra._boundary_values import compare_boundary_value, substitute_polynomial_values
from bilt.symbolic._algebra._polynomial import Polynomial
from bilt.symbolic._expressions import Expr


def test_zero_velocity_removes_energy_terms() -> None:
    m, v = Expr.symbol("m"), Expr.symbol("v")
    result = compare_boundary_value((0.5 * m * v**2).tree, {"v": 0}, 0)
    assert result.status == "identical"
    assert result.residual is not None
    assert result.residual.is_zero


def test_offset_violates_expected_boundary_value() -> None:
    x = Expr.symbol("x")
    result = compare_boundary_value((x**2 + 1).tree, {"x": 0}, 0)
    assert result.status == "different"
    assert result.residual is not None
    assert result.residual.coefficients == {(): Fraction(1)}


def test_partial_substitution_combines_terms_exactly() -> None:
    polynomial = Polynomial({("x", "x", "y"): Fraction(3), ("y",): Fraction(2, 3)})
    result = substitute_polynomial_values(polynomial, {"x": Fraction(1, 3)})
    assert result.coefficients == {("y",): Fraction(1)}


def test_fixed_fraction_is_not_rounded() -> None:
    x = Expr.symbol("x")
    result = compare_boundary_value((x**2).tree, {"x": Fraction(1, 3)}, Fraction(1, 9))
    assert result.status == "identical"


def test_singular_expression_is_not_masked_by_boundary() -> None:
    x, y = Expr.symbol("x"), Expr.symbol("y")
    result = compare_boundary_value((x / y).tree, {"x": 0, "y": 0}, 0)
    assert result.status == "unknown"
    assert result.residual is None
    assert result.reason
