"""End-to-end conditional verification of semantic mechanics models."""

import pytest

from bilt import Implementation, Interface, equation, field, preview, system
from bilt.errors import BiltPreviewError
from bilt.physics.mechanics import KineticEnergy, Mass, Momentum, Velocity, newtonian_mechanics
from bilt.verification import verify


@system
class Particle(metaclass=Interface):
    weight: Mass = field()
    speed: Velocity = field()
    stored: KineticEnergy = field()
    impulse: Momentum = field()


@equation
def energy(weight: Mass, speed: Velocity, stored: KineticEnergy) -> bool:
    return stored == 0.5 * weight * speed**2


@equation
def wrong_energy(weight: Mass, speed: Velocity, stored: KineticEnergy) -> bool:
    return stored == weight * speed**2


@equation
def momentum(weight: Mass, speed: Velocity, impulse: Momentum) -> bool:
    return impulse == weight * speed


SCOPE = frozenset({"weight", "speed", "stored", "impulse"})
BOUNDARY = frozenset({"weight", "speed"})
ASSERTIONS = {condition.key: True for condition in newtonian_mechanics.conditions}


def test_correct_particle_is_proven() -> None:
    report = verify(
        Implementation(Particle, [energy, momentum]),
        theory=newtonian_mechanics,
        scope=SCOPE,
        independent=BOUNDARY,
        assertions=ASSERTIONS,
        preview=True,
    )
    assert report.all_proven
    assert len(report.results) == len(newtonian_mechanics.properties)
    assert report.binding.sign_assumptions == (("weight", "nonnegative"),)


def test_wrong_coefficient_is_detected() -> None:
    with preview("mathematical_verification"):
        report = verify(
            Implementation(Particle, [wrong_energy, momentum]),
            theory=newtonian_mechanics,
            scope=SCOPE,
            independent=BOUNDARY,
            assertions=ASSERTIONS,
        )
    assert not report.all_proven
    assert tuple(result.status for result in report.results) == (
        "different",
        "proven",
        "proven",
        "proven",
        "proven",
    )
    evidence = report.results[0].verification
    assert evidence is not None
    assert evidence.source_equations == frozenset({"wrong_energy", "momentum"})


def test_unconfirmed_context_does_not_verify() -> None:
    report = verify(
        Implementation(Particle, [energy, momentum]),
        theory=newtonian_mechanics,
        scope=SCOPE,
        independent=BOUNDARY,
        assertions={},
        preview=True,
    )
    assert not report.all_proven
    assert all(result.status == "unknown" and result.verification is None for result in report.results)


def test_rejected_context_is_not_applicable() -> None:
    report = verify(
        Implementation(Particle, [energy, momentum]),
        theory=newtonian_mechanics,
        scope=SCOPE,
        independent=BOUNDARY,
        assertions={"mechanics.frame": False},
        preview=True,
    )
    assert all(result.status == "not_applicable" for result in report.results)


def test_missing_momentum_role_is_not_guessed() -> None:
    report = verify(
        Implementation(Particle, [energy, momentum]),
        theory=newtonian_mechanics,
        scope=SCOPE - {"impulse"},
        independent=BOUNDARY,
        assertions=ASSERTIONS,
        preview=True,
    )
    assert report.results[0].status == "unmatched"
    assert report.results[1].status == "proven"
    assert report.results[4].status == "unmatched"
    assert not report.all_proven


def test_preview_required() -> None:
    with pytest.raises(BiltPreviewError, match="mathematical_verification"):
        verify(
            Implementation(Particle, [energy, momentum]),
            theory=newtonian_mechanics,
            scope=SCOPE,
            independent=BOUNDARY,
            assertions=ASSERTIONS,
        )


def test_theory_counterexample_is_opt_in() -> None:
    report = verify(
        Implementation(Particle, [wrong_energy, momentum]),
        theory=newtonian_mechanics,
        scope=SCOPE,
        independent=BOUNDARY,
        assertions=ASSERTIONS,
        counterexamples=True,
        preview=True,
    )
    result = report.results[0]
    assert result.status == "disproven"
    assert result.verification is not None
    assert result.verification.counterexample is not None
    assert result.verification.counterexample.status == "disproven"


def test_unresolved_applicability_does_not_search() -> None:
    report = verify(
        Implementation(Particle, [wrong_energy, momentum]),
        theory=newtonian_mechanics,
        scope=SCOPE,
        independent=BOUNDARY,
        assertions={},
        counterexamples=True,
        preview=True,
    )
    assert all(result.status == "unknown" and result.verification is None for result in report.results)
