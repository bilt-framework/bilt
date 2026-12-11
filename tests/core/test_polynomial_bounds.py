"""Check independent mathematical bound expectations using exact sign evidence."""

from fractions import Fraction

import pytest

from bilt.core._mathematical_properties import Bounds, NonNegative
from bilt.core._polynomial_bounds import verify_polynomial_bounds
from bilt.symbolic._algebra._polynomial import Polynomial


def test_energy_nonnegative_conditionally() -> None:
    energy = Polynomial({("m", "v", "v"): Fraction(1, 2)})
    assert verify_polynomial_bounds(energy, NonNegative("e"), {}).status == "unknown"
    result = verify_polynomial_bounds(energy, NonNegative("e"), {"m": "nonnegative"})
    assert result.status == "proven"
    assert result.lower is not None
    assert result.lower.analysis.assumptions == (("m", "nonnegative"),)
    assert result.upper is None


def test_inclusive_exact_bounds() -> None:
    result = verify_polynomial_bounds(Polynomial({(): Fraction(1, 3)}), Bounds("eta", 0, 1), {})
    assert result.status == "proven"
    assert result.upper is not None
    assert result.upper.residual.coefficients == {(): Fraction(2, 3)}


def test_partial_proof_preserves_each_bound() -> None:
    result = verify_polynomial_bounds(Polynomial({("x", "x"): Fraction(1)}), Bounds("eta", 0, 1), {})
    assert result.status == "unknown"
    assert result.lower is not None
    assert result.lower.status == "proven"
    assert result.upper is not None
    assert result.upper.status == "unknown"


def test_opposite_weak_sign_is_not_a_counterexample() -> None:
    result = verify_polynomial_bounds(Polynomial({("x", "x"): Fraction(-1)}), NonNegative("e"), {})
    assert result.status == "unknown"


def test_circular_sign_assumption_rejected() -> None:
    with pytest.raises(ValueError, match="do not assume"):
        verify_polynomial_bounds(Polynomial({("e",): Fraction(1)}), NonNegative("e"), {"e": "nonnegative"})
