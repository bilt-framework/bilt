"""Exact structural discoveries and conditional interpretation."""

from fractions import Fraction

import pytest
from examples.elastic_element import elastic_element
from examples.physical_structure import anonymous_particle

from bilt.errors import BiltPreviewError
from bilt.physics.mechanics import linear_elasticity, newtonian_mechanics
from bilt.units.dimensions import MASS
from bilt.verification import infer_physics, infer_structure, reconstruct_potential

BOUNDARY = frozenset({"b", "c"})
THEORIES = (newtonian_mechanics, linear_elasticity)


def test_anonymous_mechanics_structure() -> None:
    report = infer_structure(
        anonymous_particle(), independent=BOUNDARY, assumptions={"b": "nonnegative"}, preview=True
    )
    structure = next(item for item in report.derivatives if (item.quantity, item.wrt) == ("a", "c"))
    assert structure.quadratic
    assert structure.matches == ("d",)
    assert structure.response_matches == ("b",)
    assert structure.response_dimension == MASS
    assert structure.response_sign.sign == "nonnegative"
    assert structure.derivative.coefficients == {("b", "c"): Fraction(1)}
    assert structure.response.coefficients == {("b",): Fraction(1)}
    assert structure.source_equations == frozenset({"first"})
    interpretations = infer_physics(report, theories=THEORIES, preview=True)
    (candidate,) = interpretations
    assert candidate.theory == newtonian_mechanics
    assert {kind.name: name for kind, name in candidate.bindings} == {
        "mechanics.kinetic_energy": "a",
        "mechanics.velocity": "c",
        "mechanics.momentum": "d",
        "mechanics.mass": "b",
    }
    assert candidate.source_equations == frozenset({"first", "second"})
    assert candidate.theory.conditions
    potential = reconstruct_potential(report, conjugate="d", wrt="c", preview=True)
    assert potential.coefficients == {("b", "c", "c"): Fraction(1, 2)}


def test_same_structure_in_elasticity() -> None:
    report = infer_structure(elastic_element(), independent=frozenset({"extension", "stiffness"}), preview=True)
    (candidate,) = infer_physics(report, theories=THEORIES, preview=True)
    assert candidate.theory == linear_elasticity
    assert candidate.structure.response_sign.sign == "unknown"
    assert candidate.structure.matches == ("force",)
    assert candidate.structure.response_matches == ("stiffness",)


def test_wrong_energy_does_not_match_momentum() -> None:
    report = infer_structure(anonymous_particle(incorrect=True), independent=BOUNDARY, preview=True)
    structure = next(item for item in report.derivatives if (item.quantity, item.wrt) == ("a", "c"))
    assert structure.quadratic
    assert structure.matches == ()
    assert structure.response_matches == ()
    assert not infer_physics(report, theories=THEORIES, preview=True)


def test_unnamed_derivative_is_discovered_without_conjugate_equation() -> None:
    report = infer_structure(anonymous_particle(include_conjugate=False), independent=BOUNDARY, preview=True)
    structure = next(item for item in report.derivatives if (item.quantity, item.wrt) == ("a", "c"))
    assert structure.derivative.coefficients == {("b", "c"): Fraction(1)}
    assert structure.matches == ()
    assert "d" in dict(report.skipped)


def test_explicit_opt_in_and_field_budget() -> None:
    with pytest.raises(BiltPreviewError, match="mathematical_verification"):
        infer_structure(anonymous_particle(), independent=BOUNDARY)
    with pytest.raises(ValueError, match="field budget"):
        infer_structure(anonymous_particle(), independent=BOUNDARY, max_fields=1, preview=True)
