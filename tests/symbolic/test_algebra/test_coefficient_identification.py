"""Exact affine identification distinguishes uniqueness, freedom and inconsistency."""

from fractions import Fraction

import pytest

from bilt.symbolic._algebra._coefficient_identification import identify_coefficients
from bilt.symbolic._algebra._polynomial import Polynomial, PolynomialAnalysisError


def test_collect_state_coefficients() -> None:
    residual = Polynomial({("a", "m"): Fraction(2), ("m",): Fraction(-1)})
    result = identify_coefficients((residual,), ("a",))
    assert result.status == "identified"
    assert result.particular == (Fraction(1, 2),)
    assert result.degrees_of_freedom == 0


def test_coupled_coefficients_leave_exact_nullspace() -> None:
    residual = Polynomial({("a", "v"): Fraction(2), ("b", "v"): Fraction(-1)})
    result = identify_coefficients((residual,), ("a", "b"))
    assert result.status == "underdetermined"
    assert result.particular == (Fraction(), Fraction())
    assert result.directions == ((Fraction(1), Fraction(2)),)
    assert result.degrees_of_freedom == 1


def test_affine_family_with_nonzero_constant() -> None:
    residual = Polynomial({("a",): Fraction(1), ("b",): Fraction(1), (): Fraction(-1)})
    result = identify_coefficients((residual,), ("a", "b"))
    assert result.status == "underdetermined"
    assert result.particular is not None
    assert sum(result.particular) == 1
    assert len(result.directions) == 1
    assert sum(result.directions[0]) == 0


def test_inconsistent_identities() -> None:
    first = Polynomial({("a",): Fraction(1), (): Fraction(-1)})
    second = Polynomial({("a",): Fraction(1), (): Fraction(-2)})
    result = identify_coefficients((first, second), ("a",))
    assert result.status == "inconsistent"
    assert result.particular is None
    assert result.degrees_of_freedom is None


def test_no_constraints() -> None:
    result = identify_coefficients((Polynomial({}),), ("a",))
    assert result.status == "underdetermined"
    assert result.directions == ((Fraction(1),),)


def test_nonlinear_parameters_rejected() -> None:
    with pytest.raises(PolynomialAnalysisError, match="nonlinear"):
        identify_coefficients((Polynomial({("a", "b"): Fraction(1)}),), ("a", "b"))
