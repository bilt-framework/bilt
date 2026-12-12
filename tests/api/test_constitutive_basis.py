"""Bounded dimensional basis generation uses exact Bilt dimension products."""

import pytest

from bilt.errors import BiltPreviewError
from bilt.units.dimensions import DIMENSIONLESS, ENERGY, LENGTH, MASS, TIME
from bilt.verification import generate_constitutive_basis


def test_mechanics_energy_and_momentum() -> None:
    dimensions = {"v": LENGTH / TIME, "m": MASS}
    energy = generate_constitutive_basis(dimensions, ENERGY, preview=True)
    momentum = generate_constitutive_basis(dimensions, MASS * LENGTH / TIME, preview=True)
    assert energy.status == momentum.status == "complete"
    assert energy.monomials == (("m", "v", "v"),)
    assert momentum.monomials == (("m", "v"),)


def test_dimensionless_modifier_and_constant() -> None:
    dimensions = {"a": DIMENSIONLESS, "x": LENGTH}
    basis = generate_constitutive_basis(dimensions, LENGTH, max_degree=2, preview=True)
    assert basis.monomials == (("x",), ("a", "x"))
    constant = generate_constitutive_basis({}, DIMENSIONLESS, preview=True)
    assert constant.monomials == ((),)


def test_empty_basis_is_complete_not_unknown() -> None:
    basis = generate_constitutive_basis({"m": MASS}, ENERGY, preview=True)
    assert basis.status == "complete"
    assert not basis.monomials


def test_candidate_budget_returns_unknown() -> None:
    basis = generate_constitutive_basis({"m": MASS, "v": LENGTH / TIME}, ENERGY, max_candidates=1, preview=True)
    assert basis.status == "unknown"
    assert not basis.monomials


def test_preview_required() -> None:
    with pytest.raises(BiltPreviewError, match="mathematical_verification"):
        generate_constitutive_basis({"m": MASS}, MASS)


def test_degree_reserves_coefficient_factor() -> None:
    with pytest.raises(ValueError, match="degree"):
        generate_constitutive_basis({"x": LENGTH}, LENGTH**4, max_degree=4, preview=True)
