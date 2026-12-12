"""Check sufficient coefficient signs without claiming complete positivity."""

from fractions import Fraction

import pytest

from bilt.symbolic._algebra._coefficient_sign import sign_constraints
from bilt.symbolic._algebra._polynomial import Polynomial, PolynomialAnalysisError


def test_even_state_monomials() -> None:
    polynomial = Polynomial({("a",): Fraction(2), ("b", "v", "v"): Fraction(12)})
    constraints = sign_constraints(polynomial, ("a", "b"), {})
    assert tuple(item.requirement for item in constraints) == ("nonnegative", "nonnegative")
    assert tuple(item.row for item in constraints) == (
        (Fraction(2), Fraction(), Fraction()),
        (Fraction(), Fraction(12), Fraction()),
    )


def test_signed_and_unknown_monomial() -> None:
    polynomial = Polynomial({("a", "x"): Fraction(1)})
    (negative,) = sign_constraints(polynomial, ("a",), {"x": "nonpositive"})
    assert negative.row == (Fraction(-1), Fraction())
    assert negative.requirement == "nonnegative"
    (unknown,) = sign_constraints(polynomial, ("a",), {})
    assert unknown.requirement == "zero"


def test_nonlinear_constraint_unsupported() -> None:
    with pytest.raises(PolynomialAnalysisError, match="nonlinear"):
        sign_constraints(Polynomial({("a", "a"): Fraction(1)}), ("a",), {})
