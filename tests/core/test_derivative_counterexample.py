"""Derivative disproof requires independent exact evaluation and local feasibility."""

from fractions import Fraction

from bilt import Implementation, Interface, equation, field, system
from bilt.core._derivative_counterexample import validate_derivative_counterexample
from bilt.core._mathematical_properties import Convexity, DifferentialIdentity, Monotonicity
from bilt.core._property_verification import verify_bound_property
from bilt.physics.mechanics import KineticEnergy, Mass, Momentum, Velocity


@system
class Particle(metaclass=Interface):
    m: Mass = field()
    v: Velocity = field()
    e: KineticEnergy = field()
    p: Momentum = field()


@equation
def wrong_energy(e: KineticEnergy, m: Mass, v: Velocity) -> bool:
    return e == -0.5 * m * v**2


@equation
def momentum(p: Momentum, m: Mass, v: Velocity) -> bool:
    return p == m * v


@equation
def wrong_momentum(p: Momentum, m: Mass, v: Velocity) -> bool:
    return p == -m * v


BOUNDARY = frozenset({"m", "v"})


def test_differential_identity_counterexample() -> None:
    model = Implementation(Particle, [wrong_energy, momentum])
    evidence = verify_bound_property(
        model, DifferentialIdentity("e", "v", "p", ("m",)), independent=BOUNDARY, assumptions={"m": "nonnegative"}
    )
    result = validate_derivative_counterexample(model, evidence, {"m": 2, "v": 3})
    assert result.status == "violated"
    assert result.local is not None
    assert result.local.status == "certified"
    assert result.derivative == Fraction(-6)
    assert result.expected == Fraction(6)
    assert result.residual == Fraction(-12)


def test_negative_curvature_is_disproven_on_free_slice() -> None:
    model = Implementation(Particle, [wrong_energy, momentum])
    evidence = verify_bound_property(
        model, Convexity("e", ("v",), ("m",)), independent=BOUNDARY, assumptions={"m": "nonnegative"}
    )
    result = validate_derivative_counterexample(model, evidence, {"m": 2, "v": 3})
    assert result.status == "violated"
    assert result.derivative == Fraction(-2)
    assert validate_derivative_counterexample(model, evidence, {"m": 0, "v": 3}).status == "not_violated"


def test_monotonicity_recomputes_sign() -> None:
    model = Implementation(Particle, [wrong_energy, wrong_momentum])
    evidence = verify_bound_property(
        model, Monotonicity("p", "v", ("m",)), independent=BOUNDARY, assumptions={"m": "nonnegative"}
    )
    result = validate_derivative_counterexample(model, evidence, {"m": 2, "v": 3})
    assert result.status == "violated"
    assert result.residual == Fraction(-2)


def test_sign_boundary_does_not_certify_local_variation() -> None:
    model = Implementation(Particle, [wrong_energy, momentum])
    evidence = verify_bound_property(
        model,
        Convexity("e", ("v",), ("m",)),
        independent=BOUNDARY,
        assumptions={"m": "nonnegative", "v": "nonnegative"},
    )
    result = validate_derivative_counterexample(model, evidence, {"m": 2, "v": 0})
    assert result.status == "unknown"
    assert result.local is not None
    assert result.local.status == "unknown"
