"""Adversarial regression cases for conditional mathematical verification."""

from typing import Annotated

from bilt import Implementation, Interface, Quantity, equation, field, grad, system
from bilt.core._local_admissibility import certify_local_coordinate
from bilt.core._mathematical_properties import Conservation, DifferentialIdentity, NonNegative
from bilt.core._model_residuals import scalar_polynomial_residuals
from bilt.core._point_admissibility import assess_exact_point
from bilt.core._point_counterexample import validate_point_counterexample
from bilt.core._property_verification import verify_bound_property
from bilt.physics.mechanics import KineticEnergy, Mass, Momentum, Velocity, newtonian_mechanics
from bilt.units import meter
from bilt.units.dimensions import LENGTH
from bilt.verification import verify

Length = Annotated[Quantity, LENGTH]


@system
class Particle(metaclass=Interface):
    m: Mass = field()
    v: Velocity = field()
    e: KineticEnergy = field()
    p: Momentum = field()


@equation
def doubled_energy(e: KineticEnergy, m: Mass, v: Velocity) -> bool:
    return e == m * v**2


@equation
def doubled_momentum(p: Momentum, m: Mass, v: Velocity) -> bool:
    return p == 2 * m * v


@equation
def derived_momentum(p: Momentum, e: KineticEnergy, m: Mass, v: Velocity) -> bool:
    return p == grad(e, wrt=v, independent=(m, v), preview=True)


def test_gradient_derived_momentum_identity_is_proven_by_construction() -> None:
    model = Implementation(Particle, [doubled_energy, derived_momentum])
    result = verify_bound_property(
        model, DifferentialIdentity("e", "v", "p", ("m",)), independent=frozenset({"m", "v"}), assumptions={}
    )
    assert result.status == "proven"
    assert result.evidence_origin == "by_construction"
    ((name, derivation),) = result.gradient_derivations
    assert name == "derived_momentum"
    assert derivation.source_equations == frozenset({"doubled_energy"})
    assert derivation.independent == frozenset({"m", "v"})
    assert derivation.wrt == "v"
    _, skipped = scalar_polynomial_residuals(model)
    assert "derived_momentum" not in skipped
    assert assess_exact_point(model, {"m": 2, "v": 3}, assumptions={}).status == "admissible"
    assert certify_local_coordinate(model, {"m": 2, "v": 3}, varying="v", assumptions={}).status == "certified"


def test_unrelated_energy_property_does_not_depend_on_gradient() -> None:
    model = Implementation(Particle, [doubled_energy, derived_momentum])
    result = verify_bound_property(
        model, NonNegative("e"), independent=frozenset({"m", "v"}), assumptions={"m": "nonnegative"}
    )
    assert result.status == "proven"
    assert result.evidence_origin == "direct_equations"
    assert result.gradient_derivations == ()


@equation
def negative_energy(e: KineticEnergy, m: Mass, v: Velocity) -> bool:
    return e == -0.5 * m * v**2


def test_gradient_does_not_prevent_validated_negative_energy_counterexample() -> None:
    model = Implementation(Particle, [negative_energy, derived_momentum])
    verification = verify_bound_property(
        model, NonNegative("e"), independent=frozenset({"m", "v"}), assumptions={"m": "nonnegative"}
    )
    result = validate_point_counterexample(model, verification, {"m": 2, "v": 3})
    assert result.status == "violated"


@equation
def explicit_momentum(p: Momentum, m: Mass, v: Velocity) -> bool:
    return p == grad(0.5 * m * v**2, wrt=v, independent=(m, v), preview=True)


def test_explicit_formula_gradient_is_independent_evidence() -> None:
    model = Implementation(Particle, [doubled_energy, explicit_momentum])
    result = verify_bound_property(
        model, DifferentialIdentity("e", "v", "p", ("m",)), independent=frozenset({"m", "v"}), assumptions={}
    )
    assert result.status == "different"
    assert result.evidence_origin == "direct_equations"
    assert result.source_equations == frozenset({"doubled_energy", "explicit_momentum"})
    _, skipped = scalar_polynomial_residuals(model)
    assert "explicit_momentum" not in skipped


@equation
def singular_energy(e: KineticEnergy, m: Mass, v: Velocity) -> bool:
    return m * e == m**2 * v**2


def test_uncertified_gradient_source_remains_unknown() -> None:
    model = Implementation(Particle, [singular_energy, derived_momentum])
    result = verify_bound_property(
        model, DifferentialIdentity("e", "v", "p", ("m",)), independent=frozenset({"m", "v"}), assumptions={}
    )
    assert result.status == "unknown"
    _, skipped = scalar_polynomial_residuals(model)
    assert "derived_momentum" in skipped
    assert assess_exact_point(model, {"m": 2, "v": 3}, assumptions={}).status == "unknown"


def test_consistent_scaling_is_not_detected_by_current_mechanics_laws() -> None:
    model = Implementation(Particle, [doubled_energy, doubled_momentum])
    report = verify(
        model,
        theory=newtonian_mechanics,
        scope=frozenset({"m", "v", "e", "p"}),
        independent=frozenset({"m", "v"}),
        assertions={condition.key: True for condition in newtonian_mechanics.conditions},
        preview=True,
    )
    # The current necessary laws are not a complete Newtonian constitutive specification.
    assert report.all_proven


@system
class Link(metaclass=Interface):
    x: Length = field()
    y: Length = field()


@equation
def negative(x: Length, y: Length) -> bool:
    return y == -x


@equation
def fixed(x: Length) -> bool:
    return x == 0.0 * meter


@equation
def contradictory(x: Length) -> bool:
    return x == 1.0 * meter


@equation
def singular(x: Length, y: Length) -> bool:
    return x * y == x * meter


@equation
def rational(x: Length, y: Length) -> bool:
    return y == 1.0 * meter**2 / x


def test_restricted_coordinate_rejects_formal_violation() -> None:
    model = Implementation(Link, [negative, fixed])
    verification = verify_bound_property(model, NonNegative("y"), independent=frozenset({"x"}), assumptions={})
    result = validate_point_counterexample(model, verification, {"x": 1})
    assert result.status == "unknown"
    assert assess_exact_point(model, {"x": 0, "y": 0}, assumptions={}).status == "admissible"
    assert certify_local_coordinate(model, {"x": 0, "y": 0}, varying="x", assumptions={}).status == "unknown"


def test_contradictory_equations_never_certify_a_point() -> None:
    model = Implementation(Link, [negative, fixed, contradictory])
    assert assess_exact_point(model, {"x": 0, "y": 0}, assumptions={}).status == "inadmissible"
    assert certify_local_coordinate(model, {"x": 0, "y": 0}, varying="x", assumptions={}).status == "unknown"


def test_singular_isolation_does_not_certify_a_bound() -> None:
    model = Implementation(Link, [singular])
    result = verify_bound_property(model, NonNegative("y"), independent=frozenset({"x"}), assumptions={})
    assert result.status == "unknown"


def test_unsupported_rational_equations_do_not_certify_point_or_slice() -> None:
    model = Implementation(Link, [rational])
    assert assess_exact_point(model, {"x": 1, "y": 1}, assumptions={}).status == "unknown"
    assert certify_local_coordinate(model, {"x": 1, "y": 1}, varying="x", assumptions={}).status == "unknown"
    result = verify_bound_property(
        model, Conservation((("x", 1), ("y", -1))), independent=frozenset({"x"}), assumptions={}
    )
    assert result.status == "unknown"
