"""Exact weak polynomial signs under explicit real-variable assumptions."""

from fractions import Fraction

from bilt.symbolic._algebra._polynomial import Polynomial
from bilt.symbolic._algebra._sign import analyze_polynomial_sign


def test_even_powers_need_no_assumption() -> None:
    polynomial = Polynomial({("v", "v"): Fraction(2), (): Fraction(1)})
    assert analyze_polynomial_sign(polynomial, {}).sign == "nonnegative"


def test_kinetic_energy_sign_depends_on_mass_assumption() -> None:
    polynomial = Polynomial({("m", "v", "v"): Fraction(1, 2)})
    assert analyze_polynomial_sign(polynomial, {}).sign == "unknown"
    result = analyze_polynomial_sign(polynomial, {"m": "nonnegative"})
    assert result.sign == "nonnegative"
    assert result.assumptions == (("m", "nonnegative"),)
    assert analyze_polynomial_sign(polynomial, {"m": "nonpositive"}).sign == "nonpositive"


def test_negative_coefficient_and_negative_odd_factor() -> None:
    polynomial = Polynomial({("x", "x", "x"): Fraction(-1)})
    assert analyze_polynomial_sign(polynomial, {"x": "nonpositive"}).sign == "nonnegative"
    assert analyze_polynomial_sign(polynomial, {"x": "nonnegative"}).sign == "nonpositive"


def test_mixed_sign_terms_remain_unknown() -> None:
    polynomial = Polynomial({("x", "x"): Fraction(1), ("x",): Fraction(-2), (): Fraction(1)})
    result = analyze_polynomial_sign(polynomial, {"x": "nonnegative"})
    assert result.sign == "unknown"
    assert result.unresolved_terms == ((), ("x",), ("x", "x"))


def test_zero_and_negative_constant() -> None:
    assert analyze_polynomial_sign(Polynomial({}), {}).sign == "zero"
    assert analyze_polynomial_sign(Polynomial({(): Fraction(-1)}), {}).sign == "nonpositive"
