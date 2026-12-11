"""Adversarial engineering workloads with independent physical truth labels."""

from typing import Annotated

import pytest
from pytest_benchmark.fixture import BenchmarkFixture  # noqa: TC002 - runtime fixture resolution
from verification_comparison import record_search
from verification_metrics import record_outcomes

from bilt import Implementation, Interface, Quantity, equation, field, grad, system
from bilt.physics.mechanics import KineticEnergy, Mass, Momentum, Velocity, newtonian_mechanics
from bilt.units import joule, kilogram, meter, second
from bilt.units.dimensions import LENGTH
from bilt.verification import verify, verify_properties
from bilt.verification.properties import DifferentialIdentity, NonNegative, Symmetry

Length = Annotated[Quantity, LENGTH]


pytestmark = pytest.mark.parametrize("counterexamples", (False, True), ids=("proof", "search"))


@system
class Particle(metaclass=Interface):
    m: Mass = field()
    v: Velocity = field()
    e: KineticEnergy = field()
    p: Momentum = field()


@equation
def kinetic(e: KineticEnergy, m: Mass, v: Velocity) -> bool:
    return e == 0.5 * m * v**2


@equation
def doubled_energy(e: KineticEnergy, m: Mass, v: Velocity) -> bool:
    return e == m * v**2


@equation
def derived_momentum(p: Momentum, e: KineticEnergy, m: Mass, v: Velocity) -> bool:
    return p == grad(e, wrt=v, independent=(m, v), preview=True)


@equation
def doubled_momentum(p: Momentum, m: Mass, v: Velocity) -> bool:
    return p == 2 * m * v


@pytest.mark.parametrize(
    ("case", "energy", "momentum", "origin"),
    (
        ("correct-derived", 9.0, 6.0, "by_construction"),
        ("correlated-derived", 18.0, 12.0, "by_construction"),
        ("correlated-direct", 18.0, 12.0, "direct_equations"),
    ),
)
def test_correlated_mechanics(  # noqa: PLR0913
    benchmark: BenchmarkFixture, case: str, energy: float, momentum: float, origin: str, *, counterexamples: bool
) -> None:
    correct = case == "correct-derived"
    model = Implementation(
        Particle,
        [kinetic if correct else doubled_energy, doubled_momentum if case == "correlated-direct" else derived_momentum],
    )
    with model:
        particle = Particle(m=2.0 * kilogram, v=3.0 * meter / second)
        assert particle.e == energy * joule
        assert particle.p == momentum * kilogram * meter / second
    benchmark.group = "physical-verification"
    benchmark.extra_info.update({"family": "correlated-mechanics", "case": case, "model_correct": correct})
    report = benchmark.pedantic(
        verify,
        args=(model,),
        kwargs={
            "theory": newtonian_mechanics,
            "scope": frozenset({"m", "v", "e", "p"}),
            "independent": frozenset({"m", "v"}),
            "assertions": {condition.key: True for condition in newtonian_mechanics.conditions},
            "preview": True,
            "counterexamples": counterexamples,
        },
        rounds=5,
        iterations=1,
    )
    actual = tuple(result.status for result in report.results)
    record_search(benchmark.extra_info, counterexamples, tuple(result.verification for result in report.results))
    assert report.all_proven
    evidence = report.results[0].verification
    assert evidence is not None
    assert evidence.evidence_origin == origin
    # Both correlated errors satisfy every necessary property currently tested.
    record_outcomes(benchmark.extra_info, (True, True, True, True, True), actual)
    benchmark.extra_info["evidence_origins"] = [
        result.verification.evidence_origin if result.verification else "unavailable" for result in report.results
    ]


@system
class MovingParticle(metaclass=Interface):
    m: Mass = field()
    v: Velocity = field()
    w: Velocity = field()
    e: KineticEnergy = field()
    p: Momentum = field()


@equation
def linked_speed(v: Velocity, w: Velocity) -> bool:
    return w == v


@equation
def mixed_energy(e: KineticEnergy, m: Mass, v: Velocity, w: Velocity) -> bool:
    return e == 0.5 * m * v * w


@equation
def held_speed_momentum(p: Momentum, e: KineticEnergy, m: Mass, v: Velocity, w: Velocity) -> bool:
    return p == grad(e, wrt=v, independent=(m, v, w), preview=True)


def test_incorrect_derivative_boundary(benchmark: BenchmarkFixture, *, counterexamples: bool) -> None:
    model = Implementation(MovingParticle, [linked_speed, mixed_energy, held_speed_momentum])
    with model:
        particle = MovingParticle(m=2.0 * kilogram, v=3.0 * meter / second)
        assert particle.e == 9.0 * joule
        assert particle.p == 3.0 * kilogram * meter / second
    benchmark.group = "physical-verification"
    benchmark.extra_info.update({"family": "derivative-boundary", "model_correct": False})
    report = benchmark.pedantic(
        verify_properties,
        args=(model, (DifferentialIdentity("e", "v", "p", ("m",)),)),
        kwargs={"independent": frozenset({"m", "v"}), "preview": True, "counterexamples": counterexamples},
        rounds=5,
        iterations=1,
    )
    result = report.results[0]
    record_search(benchmark.extra_info, counterexamples, report.results)
    assert result.status == ("disproven" if counterexamples else "different")
    assert result.evidence_origin == "gradient_derived"
    record_outcomes(benchmark.extra_info, (False,), (result.status,))
    benchmark.extra_info["evidence_origins"] = [result.evidence_origin]


@system
class Link(metaclass=Interface):
    x: Length = field()
    y: Length = field()
    z: Length = field()


@equation
def symmetric(x: Length, y: Length, z: Length) -> bool:
    return z == x + y


@equation
def asymmetric(x: Length, y: Length, z: Length) -> bool:
    return z == 2 * x + y


@pytest.mark.parametrize(("correct", "expected", "value"), ((True, "proven", 5.0), (False, "different", 7.0)))
def test_exchange_symmetry(
    benchmark: BenchmarkFixture, expected: str, value: float, *, counterexamples: bool, correct: bool
) -> None:
    model = Implementation(Link, [symmetric if correct else asymmetric])
    with model:
        assert Link(x=2.0 * meter, y=3.0 * meter).z == value * meter
    benchmark.group = "physical-verification"
    benchmark.extra_info.update({"family": "exchange-symmetry", "model_correct": correct})
    report = benchmark.pedantic(
        verify_properties,
        args=(model, (Symmetry("z", ("x", "y")),)),
        kwargs={"independent": frozenset({"x", "y"}), "preview": True, "counterexamples": counterexamples},
        rounds=5,
        iterations=1,
    )
    result = report.results[0]
    record_search(benchmark.extra_info, counterexamples, report.results)
    assert result.status == ("disproven" if counterexamples and not correct else expected)
    record_outcomes(benchmark.extra_info, (correct,), (result.status,))
    benchmark.extra_info["evidence_origins"] = [result.evidence_origin]


@system
class Reciprocal(metaclass=Interface):
    x: Length = field()
    y: Length = field()


@equation
def reciprocal(x: Length, y: Length) -> bool:
    return y == 1.0 * meter**2 / x


@equation
def negative_reciprocal(x: Length, y: Length) -> bool:
    return y == -1.0 * meter**2 / x


@pytest.mark.parametrize(("correct", "value"), ((True, 0.5), (False, -0.5)))
def test_unsupported_but_numerically_solvable(
    benchmark: BenchmarkFixture, value: float, *, counterexamples: bool, correct: bool
) -> None:
    model = Implementation(Reciprocal, [reciprocal if correct else negative_reciprocal])
    with model:
        assert Reciprocal(x=2.0 * meter).y == value * meter
    benchmark.group = "physical-verification"
    benchmark.extra_info.update({"family": "reciprocal", "model_correct": correct})
    # The physical domain is x > 0. Zero is singular, not a feasible point.
    # A nonnegative sign assumption alone does not certify definedness.
    report = benchmark.pedantic(
        verify_properties,
        args=(model, (NonNegative("y"),)),
        kwargs={
            "independent": frozenset({"x"}),
            "assumptions": {"x": "nonnegative"},
            "preview": True,
            "counterexamples": counterexamples,
        },
        rounds=5,
        iterations=1,
    )
    result = report.results[0]
    record_search(benchmark.extra_info, counterexamples, report.results)
    assert result.status == "unknown"
    record_outcomes(benchmark.extra_info, (correct,), (result.status,))
    benchmark.extra_info["evidence_origins"] = [result.evidence_origin]
