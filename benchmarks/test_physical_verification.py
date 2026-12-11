"""Paired engineering verification workloads with independent expected outcomes."""

from typing import Annotated

import pytest
from pytest_benchmark.fixture import BenchmarkFixture  # noqa: TC002 - runtime fixture resolution
from verification_comparison import record_search
from verification_metrics import record_evidence_origins, record_outcomes

from bilt import Implementation, Interface, Quantity, equation, field, system
from bilt.physics.mechanics import (
    Displacement,
    ElasticEnergy,
    ElasticForce,
    KineticEnergy,
    Mass,
    Momentum,
    Stiffness,
    Velocity,
    linear_elasticity,
    newtonian_mechanics,
)
from bilt.units import fraction, joule, kilogram, meter, newton, second, watt
from bilt.units.dimensions import DIMENSIONLESS, MASS, POWER, TIME
from bilt.verification import verify, verify_properties
from bilt.verification.properties import Bounds, Conservation

MassFlow = Annotated[Quantity, MASS / TIME]
Power = Annotated[Quantity, POWER]
Efficiency = Annotated[Quantity, DIMENSIONLESS]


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
def doubled(e: KineticEnergy, m: Mass, v: Velocity) -> bool:
    return e == m * v**2


@equation
def negative(e: KineticEnergy, m: Mass, v: Velocity) -> bool:
    return e == -0.5 * m * v**2


@equation
def offset(e: KineticEnergy, m: Mass, v: Velocity) -> bool:
    return e == 0.5 * m * v**2 + 1.0 * joule


@equation
def momentum(p: Momentum, m: Mass, v: Velocity) -> bool:
    return p == m * v


@pytest.mark.parametrize(
    ("case", "expected", "energy"),
    (
        ("correct", ("proven", "proven", "proven", "proven", "proven"), 9.0),
        ("coefficient", ("different", "proven", "proven", "proven", "proven"), 18.0),
        ("negative", ("different", "unknown", "unknown", "proven", "proven"), -9.0),
        ("offset", ("proven", "proven", "proven", "different", "proven"), 10.0),
    ),
)
def test_particle_verification(
    benchmark: BenchmarkFixture, case: str, expected: tuple[str, ...], energy: float, *, counterexamples: bool
) -> None:
    equations = {"correct": kinetic, "coefficient": doubled, "negative": negative, "offset": offset}
    model = Implementation(Particle, [equations[case], momentum])
    with model:
        assert Particle(m=2.0 * kilogram, v=3.0 * meter / second).e == energy * joule
    benchmark.group = "physical-verification"
    benchmark.extra_info["case"] = case
    benchmark.extra_info["family"] = "particle"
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
    assert actual == tuple(
        "disproven" if counterexamples and status != "proven" else status for status in expected
    )
    truth = {
        "correct": (True, True, True, True, True),
        "coefficient": (False, True, True, True, True),
        "negative": (False, False, False, True, True),
        "offset": (True, True, True, False, True),
    }
    record_outcomes(benchmark.extra_info, truth[case], actual)
    record_evidence_origins(
        benchmark.extra_info,
        tuple(
            result.verification.evidence_origin if result.verification else "unavailable" for result in report.results
        ),
    )


@system
class Spring(metaclass=Interface):
    k: Stiffness = field()
    x: Displacement = field()
    e: ElasticEnergy = field()
    f: ElasticForce = field()


@equation
def elastic_energy(e: ElasticEnergy, k: Stiffness, x: Displacement) -> bool:
    return e == 0.5 * k * x**2


@equation
def applied_force(f: ElasticForce, k: Stiffness, x: Displacement) -> bool:
    return f == k * x


@equation
def wrong_force(f: ElasticForce, k: Stiffness, x: Displacement) -> bool:
    return f == -k * x


@pytest.mark.parametrize(
    ("incorrect", "expected", "force"),
    (
        (False, ("proven", "proven", "proven", "proven", "proven"), 6.0),
        (True, ("different", "proven", "proven", "proven", "unknown"), -6.0),
    ),
)
def test_elastic_verification(
    benchmark: BenchmarkFixture, expected: tuple[str, ...], force: float, *, counterexamples: bool, incorrect: bool
) -> None:
    model = Implementation(Spring, [elastic_energy, wrong_force if incorrect else applied_force])
    with model:
        assert Spring(k=2.0 * newton / meter, x=3.0 * meter).f == force * newton
    benchmark.group = "physical-verification"
    benchmark.extra_info["family"] = "elastic"
    benchmark.extra_info["incorrect"] = incorrect
    report = benchmark.pedantic(
        verify,
        args=(model,),
        kwargs={
            "theory": linear_elasticity,
            "scope": frozenset({"k", "x", "e", "f"}),
            "independent": frozenset({"k", "x"}),
            "assertions": {condition.key: True for condition in linear_elasticity.conditions},
            "preview": True,
            "counterexamples": counterexamples,
        },
        rounds=5,
        iterations=1,
    )
    actual = tuple(result.status for result in report.results)
    record_search(benchmark.extra_info, counterexamples, tuple(result.verification for result in report.results))
    assert actual == tuple(
        "disproven" if counterexamples and status != "proven" else status for status in expected
    )
    record_outcomes(benchmark.extra_info, (not incorrect, True, True, True, not incorrect), actual)
    record_evidence_origins(
        benchmark.extra_info,
        tuple(
            result.verification.evidence_origin if result.verification else "unavailable" for result in report.results
        ),
    )


@system
class Junction(metaclass=Interface):
    inlet: MassFlow = field()
    first: MassFlow = field()
    second: MassFlow = field()


@equation
def flow_balance(inlet: MassFlow, first: MassFlow, second: MassFlow) -> bool:
    return inlet == first + second


@equation
def wrong_balance(inlet: MassFlow, first: MassFlow, second: MassFlow) -> bool:
    return inlet == first + 2 * second


@pytest.mark.parametrize(("incorrect", "expected", "inlet"), ((False, "proven", 5.0), (True, "unknown", 8.0)))
def test_flow_verification(
    benchmark: BenchmarkFixture, expected: str, inlet: float, *, counterexamples: bool, incorrect: bool
) -> None:
    model = Implementation(Junction, [wrong_balance if incorrect else flow_balance])
    with model:
        assert (
            Junction(first=2.0 * kilogram / second, second=3.0 * kilogram / second).inlet == inlet * kilogram / second
        )
    benchmark.group = "physical-verification"
    benchmark.extra_info["family"] = "mass-flow"
    benchmark.extra_info["incorrect"] = incorrect
    report = benchmark.pedantic(
        verify_properties,
        args=(model, (Conservation((("inlet", 1), ("first", -1), ("second", -1))),)),
        kwargs={"independent": frozenset({"first", "second"}), "preview": True, "counterexamples": counterexamples},
        rounds=5,
        iterations=1,
    )
    actual = report.results[0].status
    record_search(benchmark.extra_info, counterexamples, report.results)
    assert actual == ("disproven" if counterexamples and incorrect else expected)
    record_outcomes(benchmark.extra_info, (not incorrect,), (actual,))
    record_evidence_origins(benchmark.extra_info, (report.results[0].evidence_origin,))


@system
class Heater(metaclass=Interface):
    power: Power = field()
    loss: Power = field()
    useful: Power = field()


@equation
def heat_balance(power: Power, loss: Power, useful: Power) -> bool:
    return power == useful + loss


@equation
def wrong_heat_balance(power: Power, loss: Power, useful: Power) -> bool:
    return power == useful + 0.5 * loss


@pytest.mark.parametrize(("incorrect", "expected", "useful"), ((False, "proven", 80.0), (True, "unknown", 90.0)))
def test_heat_verification(
    benchmark: BenchmarkFixture, expected: str, useful: float, *, counterexamples: bool, incorrect: bool
) -> None:
    model = Implementation(Heater, [wrong_heat_balance if incorrect else heat_balance])
    with model:
        assert Heater(power=100.0 * watt, loss=20.0 * watt).useful == useful * watt
    benchmark.group = "physical-verification"
    benchmark.extra_info["family"] = "heat"
    benchmark.extra_info["incorrect"] = incorrect
    report = benchmark.pedantic(
        verify_properties,
        args=(model, (Conservation((("power", 1), ("useful", -1), ("loss", -1))),)),
        kwargs={"independent": frozenset({"power", "loss"}), "preview": True, "counterexamples": counterexamples},
        rounds=5,
        iterations=1,
    )
    actual = report.results[0].status
    record_search(benchmark.extra_info, counterexamples, report.results)
    assert actual == ("disproven" if counterexamples and incorrect else expected)
    record_outcomes(benchmark.extra_info, (not incorrect,), (actual,))
    record_evidence_origins(benchmark.extra_info, (report.results[0].evidence_origin,))


@system
class Device(metaclass=Interface):
    eta: Efficiency = field()


@equation
def efficiency(eta: Efficiency) -> bool:
    return eta == 0.8 * fraction


@equation
def wrong_efficiency(eta: Efficiency) -> bool:
    return eta == 1.2 * fraction


@pytest.mark.parametrize(("incorrect", "expected"), ((False, "proven"), (True, "unknown")))
def test_efficiency_bounds(
    benchmark: BenchmarkFixture, expected: str, *, counterexamples: bool, incorrect: bool
) -> None:
    model = Implementation(Device, [wrong_efficiency if incorrect else efficiency])
    benchmark.group = "physical-verification"
    benchmark.extra_info["family"] = "efficiency"
    benchmark.extra_info["incorrect"] = incorrect
    report = benchmark.pedantic(
        verify_properties,
        args=(model, (Bounds("eta", 0, 1),)),
        kwargs={"independent": frozenset(), "preview": True, "counterexamples": counterexamples},
        rounds=5,
        iterations=1,
    )
    actual = report.results[0].status
    record_search(benchmark.extra_info, counterexamples, report.results)
    assert actual == ("disproven" if counterexamples and incorrect else expected)
    record_outcomes(benchmark.extra_info, (not incorrect,), (actual,))
    record_evidence_origins(benchmark.extra_info, (report.results[0].evidence_origin,))
