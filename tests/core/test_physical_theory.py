"""Theory applicability is explicit and independent of mathematical proof."""

import pytest

from bilt.core._mathematical_properties import NonNegative
from bilt.core._physical_theory import ApplicabilityCondition, CoordinateSign, PhysicalTheory, assess_applicability
from bilt.core._quantity_kind import QuantityKind
from bilt.units.dimensions import ENERGY, MASS

ENERGY_KIND = QuantityKind("mechanics.kinetic_energy", ENERGY)
MASS_KIND = QuantityKind("mechanics.mass", MASS)
FRAME = ApplicabilityCondition("mechanics.frame", "Same inertial reference frame")
SCALAR = ApplicabilityCondition("mechanics.scalar", "Scalar Newtonian motion")
THEORY = PhysicalTheory(
    "mechanics",
    (NonNegative(ENERGY_KIND),),
    (FRAME, SCALAR),
    (CoordinateSign(MASS_KIND, "nonnegative"),),
)


def test_missing_assertions_are_not_false() -> None:
    assessment = assess_applicability(THEORY, {FRAME.key: True})
    assert assessment.status == "unknown"
    assert assessment.satisfied == (FRAME,)
    assert assessment.unresolved == (SCALAR,)


def test_false_condition_prevents_application() -> None:
    assessment = assess_applicability(THEORY, {FRAME.key: False})
    assert assessment.status == "not_applicable"
    assert assessment.rejected == (FRAME,)
    assert assessment.unresolved == (SCALAR,)


def test_applicability_does_not_prove_sign_assumptions() -> None:
    assessment = assess_applicability(THEORY, {FRAME.key: True, SCALAR.key: True})
    assert assessment.status == "applicable"
    assert THEORY.assumptions == (CoordinateSign(MASS_KIND, "nonnegative"),)
    assert THEORY.properties == (NonNegative(ENERGY_KIND),)


def test_unknown_assertion_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown"):
        assess_applicability(THEORY, {"other": True})


def test_duplicate_conditions_rejected() -> None:
    with pytest.raises(ValueError, match="unique"):
        PhysicalTheory("duplicate", (NonNegative(ENERGY_KIND),), (FRAME, FRAME))
