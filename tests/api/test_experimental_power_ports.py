"""Power-port candidates from ordinary acausal equations and dimensions."""

from typing import Annotated

import pytest

from bilt import Implementation, Interface, Quantity, equation, field, system
from bilt.experimental import assess_power_ports, discover_power_ports
from bilt.units import ampere, fraction, meter, newton, pascal, second, volt, watt
from bilt.units.dimensions import CURRENT, FORCE, LENGTH, POWER, PRESSURE, RESISTANCE, TIME, VOLTAGE, VOLUME

Voltage = Annotated[Quantity, VOLTAGE]
Current = Annotated[Quantity, CURRENT]
Torque = Annotated[Quantity, FORCE * LENGTH]
AngularVelocity = Annotated[Quantity, TIME**-1]
MotorConstant = Annotated[Quantity, VOLTAGE * TIME]
Pressure = Annotated[Quantity, PRESSURE]
VolumeFlow = Annotated[Quantity, VOLUME / TIME]
Power = Annotated[Quantity, POWER]
Resistance = Annotated[Quantity, RESISTANCE]


@system
class Motor(metaclass=Interface):
    voltage: Voltage = field()
    current: Current = field()
    torque: Torque = field()
    angular_velocity: AngularVelocity = field()
    motor_constant: MotorConstant = field()
    unused_voltage: Voltage = field()


@equation
def back_emf(voltage: Voltage, motor_constant: MotorConstant, angular_velocity: AngularVelocity) -> bool:
    return voltage == motor_constant * angular_velocity


@equation
def motor_torque(torque: Torque, motor_constant: MotorConstant, current: Current) -> bool:
    return torque == motor_constant * current


def test_motor_pairs_are_dimensional_candidates_not_proven_bonds() -> None:
    model = Implementation(Motor, [back_emf, motor_torque])
    report = discover_power_ports(model)
    candidates = {candidate.domain: candidate for candidate in report.candidates}
    assert set(candidates) == {"electrical", "rotational"}
    assert candidates["electrical"].effort == "voltage"
    assert candidates["electrical"].flow == "current"
    assert candidates["rotational"].effort == "torque"
    assert candidates["rotational"].flow == "angular_velocity"
    for candidate in report.candidates:
        assert candidate.evidence == "dimensional_candidate"
        assert candidate.participating_equations == ("back_emf", "motor_torque")
        assert not candidate.shared_factor_pairs
    assert report.power_balances.identities == ()


def test_evaluate_motor_without_a_declared_power_port() -> None:
    model = Implementation(Motor, [back_emf, motor_torque])
    report = assess_power_ports(
        model,
        {
            "motor_constant": 2.0 * (volt * second),
            "current": 3.0 * ampere,
            "angular_velocity": 4.0 * (fraction / second),
        },
    )
    values = {value.candidate.domain: value for value in report.values}
    assert set(values) == {"electrical", "rotational"}
    for value in values.values():
        assert value.power is not None
        assert value.power.convert_to(watt).value == pytest.approx(24.0)
    assert values["electrical"].sources == {"voltage": "computed", "current": "input"}
    assert values["rotational"].sources == {"torque": "computed", "angular_velocity": "input"}


def test_evaluate_motor_in_reverse_and_keep_observations_separate() -> None:
    model = Implementation(Motor, [back_emf, motor_torque])
    report = assess_power_ports(
        model,
        {
            "motor_constant": 2.0 * (volt * second),
            "voltage": 8.0 * volt,
            "torque": 6.0 * (newton * meter),
        },
    )
    for value in report.values:
        assert value.power is not None
        assert value.power.convert_to(watt).value == pytest.approx(24.0)
    observed = assess_power_ports(
        model,
        {
            "motor_constant": 2.0 * (volt * second),
            "current": 3.0 * ampere,
            "angular_velocity": 4.0 * (fraction / second),
        },
        observations={"torque": 5.0 * (newton * meter)},
    )
    values = {value.candidate.domain: value for value in observed.values}
    electrical = values["electrical"]
    rotational = values["rotational"]
    assert electrical.power is not None
    assert electrical.power.convert_to(watt).value == pytest.approx(24.0)
    assert rotational.power is not None
    assert rotational.power.convert_to(watt).value == pytest.approx(20.0)
    assert rotational.sources["torque"] == "observation"


@system
class HydraulicPort(metaclass=Interface):
    pressure: Pressure = field()
    flow: VolumeFlow = field()
    power: Power = field()


@equation
def hydraulic_power(pressure: Pressure, flow: VolumeFlow, power: Power) -> bool:
    return power == pressure * flow


def test_hydraulic_product_has_exact_equation_evidence() -> None:
    model = Implementation(HydraulicPort, [hydraulic_power])
    report = assess_power_ports(model, {"pressure": 2000.0 * pascal, "flow": 0.01 * (meter**3 / second)})
    assert len(report.values) == 1
    value = report.values[0]
    assert value.candidate.domain == "hydraulic"
    assert value.candidate.effort == "pressure"
    assert value.candidate.flow == "flow"
    assert value.candidate.product_equations == ("hydraulic_power",)
    assert value.candidate.identity_equations == ("hydraulic_power",)
    assert value.candidate.evidence == "derived_identity"
    assert value.power is not None
    assert value.power.convert_to(watt).value == pytest.approx(20.0)


@system
class TwoResistors(metaclass=Interface):
    v1: Voltage = field()
    v2: Voltage = field()
    i1: Current = field()
    i2: Current = field()
    r1: Resistance = field()
    r2: Resistance = field()


@equation
def ohm1(v1: Voltage, i1: Current, r1: Resistance) -> bool:
    return v1 == r1 * i1


@equation
def ohm2(v2: Voltage, i2: Current, r2: Resistance) -> bool:
    return v2 == r2 * i2


def test_dimensional_pairing_does_not_resolve_shared_factor_ambiguity() -> None:
    model = Implementation(TwoResistors, [ohm1, ohm2])
    candidates = discover_power_ports(model).candidates
    assert {candidate.factors for candidate in candidates} == {
        ("i1", "v1"),
        ("i1", "v2"),
        ("i2", "v1"),
        ("i2", "v2"),
    }
    for candidate in candidates:
        assert candidate.evidence == "dimensional_candidate"
        assert len(candidate.shared_factor_pairs) == 2  # noqa: PLR2004
