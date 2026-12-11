"""Exact witness search distinguishes violations from incomplete finite search."""

from fractions import Fraction

import pytest

from bilt.symbolic._algebra._polynomial import Polynomial
from bilt.symbolic._algebra._witness import find_polynomial_witness


def test_negative_energy_has_sign_admissible_witness() -> None:
    residual = Polynomial({("m", "v", "v"): Fraction(-1, 2)})
    search = find_polynomial_witness(
        residual,
        "nonnegative",
        independent=frozenset({"m", "v"}),
        assumptions={"m": "nonnegative"},
        candidates={"m": (-2, 2), "v": (3,)},
    )
    assert search.witness is not None
    assert search.witness.coordinates == (("m", Fraction(2)), ("v", Fraction(3)))
    assert search.witness.residual == Fraction(-9)
    assert search.examined == 1


def test_nonzero_identity_residual_is_exact() -> None:
    search = find_polynomial_witness(
        Polynomial({("x",): Fraction(1, 3)}),
        "zero",
        independent=frozenset({"x"}),
        assumptions={},
        candidates={"x": (0, Fraction(1, 3))},
    )
    assert search.witness is not None
    assert search.witness.residual == Fraction(1, 9)
    assert search.examined == len((0, 1))


def test_budget_is_distinct_from_exhaustion() -> None:
    residual = Polynomial({("x",): Fraction(1)})
    search = find_polynomial_witness(residual, "zero", independent=frozenset({"x"}), assumptions={}, max_points=1)
    assert search.witness is None
    assert not search.exhausted
    assert search.examined == 1


def test_exhausted_grid_does_not_prove_property() -> None:
    search = find_polynomial_witness(
        Polynomial({("x",): Fraction(1)}),
        "nonnegative",
        independent=frozenset({"x"}),
        assumptions={"x": "nonnegative"},
        candidates={"x": (-1, 0, 1)},
    )
    assert search.witness is None
    assert search.exhausted
    assert search.examined == len((0, 1))


def test_empty_filtered_grid_and_constant_residual() -> None:
    residual = Polynomial({(): Fraction(1)})
    search = find_polynomial_witness(
        residual,
        "nonpositive",
        independent=frozenset({"x"}),
        assumptions={"x": "nonnegative"},
        candidates={"x": (-1,)},
    )
    assert search.witness is None
    assert search.examined == 0
    assert search.exhausted
    search = find_polynomial_witness(residual, "nonpositive", independent=frozenset(), assumptions={})
    assert search.witness is not None
    assert search.witness.coordinates == ()
    assert search.witness.residual == 1


def test_unresolved_symbols_are_rejected() -> None:
    with pytest.raises(ValueError, match="independent"):
        find_polynomial_witness(
            Polynomial({("output",): Fraction(1)}), "zero", independent=frozenset({"x"}), assumptions={}
        )
