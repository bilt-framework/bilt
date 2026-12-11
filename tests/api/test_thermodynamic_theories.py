"""Preview thermodynamic theories bind scoped roles and check necessary laws."""

import pytest

from bilt import Implementation, Interface, equation, field, system
from bilt.physics.thermodynamics import (
    Efficiency,
    EnergyIn,
    EnergyLoss,
    EnergyOut,
    EntropyGeneration,
    MassIn,
    MassOut,
    SpecificEnthalpy,
    SpecificEntropy,
    SpecificVolume,
    ThermodynamicPressure,
    ThermodynamicTemperature,
    conversion_efficiency,
    enthalpy_identities,
    entropy_admissibility,
    steady_energy_balance,
    steady_mass_balance,
)
from bilt.units import fraction, kelvin, kilogram, meter, watt
from bilt.verification import verify


@system
class Converter(metaclass=Interface):
    supply: EnergyIn = field()
    useful: EnergyOut = field()
    loss: EnergyLoss = field()


@equation
def energy_balance(supply: EnergyIn, useful: EnergyOut, loss: EnergyLoss) -> bool:
    return supply == useful + loss


@equation
def wrong_balance(supply: EnergyIn, useful: EnergyOut, loss: EnergyLoss) -> bool:
    return supply == useful + 2 * loss


@pytest.mark.parametrize(("correct", "expected"), ((True, "proven"), (False, "disproven")))
def test_energy_balance(expected: str, *, correct: bool) -> None:
    model = Implementation(Converter, [energy_balance if correct else wrong_balance])
    report = verify(
        model,
        theory=steady_energy_balance,
        scope=frozenset({"supply", "useful", "loss"}),
        independent=frozenset({"useful", "loss"}),
        assertions={condition.key: True for condition in steady_energy_balance.conditions},
        counterexamples=True,
        preview=True,
    )
    assert report.results[0].status == expected


@system
class Junction(metaclass=Interface):
    incoming: MassIn = field()
    outgoing: MassOut = field()


@equation
def mass_balance(incoming: MassIn, outgoing: MassOut) -> bool:
    return incoming == outgoing


def test_mass_balance() -> None:
    report = verify(
        Implementation(Junction, [mass_balance]),
        theory=steady_mass_balance,
        scope=frozenset({"incoming", "outgoing"}),
        independent=frozenset({"incoming"}),
        assertions={condition.key: True for condition in steady_mass_balance.conditions},
        preview=True,
    )
    assert report.all_proven


@system
class Device(metaclass=Interface):
    eta: Efficiency = field()
    generation: EntropyGeneration = field()


@equation
def efficiency(eta: Efficiency) -> bool:
    return eta == 0.8 * fraction


@equation
def invalid_efficiency(eta: Efficiency) -> bool:
    return eta == 1.2 * fraction


@equation
def entropy(generation: EntropyGeneration) -> bool:
    return generation == 2.0 * watt / kelvin


@equation
def invalid_entropy(generation: EntropyGeneration) -> bool:
    return generation == -2.0 * watt / kelvin


@pytest.mark.parametrize(("correct", "expected"), ((True, "proven"), (False, "disproven")))
def test_admissibility(expected: str, *, correct: bool) -> None:
    model = Implementation(
        Device, [efficiency if correct else invalid_efficiency, entropy if correct else invalid_entropy]
    )
    for theory, field_name in ((conversion_efficiency, "eta"), (entropy_admissibility, "generation")):
        report = verify(
            model,
            theory=theory,
            scope=frozenset({field_name}),
            independent=frozenset(),
            assertions={condition.key: True for condition in theory.conditions},
            counterexamples=True,
            preview=True,
        )
        assert report.results[0].status == expected


def test_cop_excluded_by_context() -> None:
    report = verify(
        Implementation(Device, [invalid_efficiency, entropy]),
        theory=conversion_efficiency,
        scope=frozenset({"eta"}),
        independent=frozenset(),
        assertions={"thermodynamics.efficiency_metric": False},
        counterexamples=True,
        preview=True,
    )
    assert report.results[0].status == "not_applicable"


@system
class State(metaclass=Interface):
    h: SpecificEnthalpy = field()
    s: SpecificEntropy = field()
    p: ThermodynamicPressure = field()
    t: ThermodynamicTemperature = field()
    v: SpecificVolume = field()


@equation
def enthalpy(h: SpecificEnthalpy, s: SpecificEntropy, p: ThermodynamicPressure) -> bool:
    return h == 300.0 * kelvin * s + 1.0 * meter**3 / kilogram * p


@equation
def temperature(t: ThermodynamicTemperature) -> bool:
    return t == 300.0 * kelvin


@equation
def wrong_temperature(t: ThermodynamicTemperature) -> bool:
    return t == 600.0 * kelvin


@equation
def volume(v: SpecificVolume) -> bool:
    return v == 1.0 * meter**3 / kilogram


@pytest.mark.parametrize(("correct", "expected"), ((True, "proven"), (False, "disproven")))
def test_enthalpy_identities(expected: str, *, correct: bool) -> None:
    model = Implementation(State, [enthalpy, temperature if correct else wrong_temperature, volume])
    report = verify(
        model,
        theory=enthalpy_identities,
        scope=frozenset({"h", "s", "p", "t", "v"}),
        independent=frozenset({"s", "p"}),
        assertions={condition.key: True for condition in enthalpy_identities.conditions},
        counterexamples=True,
        preview=True,
    )
    assert tuple(result.status for result in report.results) == (expected, "proven")
