"""Prove polynomial identities by exact linear combinations of source residuals."""

from fractions import Fraction

from bilt.symbolic._algebra._certificate import polynomial_certificate
from bilt.symbolic._algebra._polynomial import Polynomial, as_polynomial
from bilt.symbolic._expressions import Expr


def test_certificate_replays_exact_fractional_weights() -> None:
    x, y, z = Expr.symbol("x"), Expr.symbol("y"), Expr.symbol("z")
    residuals = {
        "first": dict(as_polynomial((2 * x - y).tree).coefficients),
        "second": dict(as_polynomial((y - 3 * z).tree).coefficients),
    }
    target = as_polynomial((x - 1.5 * z).tree)
    weights = polynomial_certificate(residuals, target.coefficients)
    assert weights == {"first": Fraction(1, 2), "second": Fraction(1, 2)}
    assert weights is not None
    combined: dict[tuple[str, ...], Fraction] = {}
    for name, weight in weights.items():
        for term, coefficient in residuals[name].items():
            combined[term] = combined.get(term, Fraction()) + weight * coefficient
    assert Polynomial(combined).coefficients == target.coefficients


def test_expected_law_outside_span_is_unproven() -> None:
    x, y, z = Expr.symbol("x"), Expr.symbol("y"), Expr.symbol("z")
    residuals = {"first": dict(as_polynomial((x - y).tree).coefficients)}
    assert polynomial_certificate(residuals, as_polynomial((x - z).tree).coefficients) is None


def test_redundant_equations_and_zero_target() -> None:
    x, y = Expr.symbol("x"), Expr.symbol("y")
    residuals = {
        "a": dict(as_polynomial((x - y).tree).coefficients),
        "b": dict(as_polynomial((2 * x - 2 * y).tree).coefficients),
    }
    assert polynomial_certificate(residuals, as_polynomial((x - y).tree).coefficients) == {"a": Fraction(1)}
    assert polynomial_certificate(residuals, {}) == {}


def test_nonlinear_monomials_do_not_require_numerical_sampling() -> None:
    x, y, z = Expr.symbol("x"), Expr.symbol("y"), Expr.symbol("z")
    residuals = {
        "a": dict(as_polynomial((y - x**2).tree).coefficients),
        "b": dict(as_polynomial((z + x**2).tree).coefficients),
    }
    assert polynomial_certificate(residuals, as_polynomial((y + z).tree).coefficients) == {
        "a": Fraction(1),
        "b": Fraction(1),
    }
