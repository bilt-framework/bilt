"""Power-port candidates from ordinary acausal equations and dimensions."""

from fractions import Fraction
from typing import Annotated

import pytest

from bilt import Implementation, Interface, Quantity, equation, field, system
from bilt.experimental import (
    assess_power_ports,
    audit_plan_conservation,
    discover_bond_elements,
    discover_power_ports,
    inspect_plan_conservation,
)
from bilt.units import ampere, fraction, meter, newton, pascal, second, volt, watt
from bilt.units.dimensions import (
    CURRENT,
    DIMENSIONLESS,
    FORCE,
    LENGTH,
    POWER,
    PRESSURE,
    RESISTANCE,
    TIME,
    VOLTAGE,
    VOLUME,
)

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


def test_recognises_gyrator_with_exact_power_certificate() -> None:
    model = Implementation(Motor, [back_emf, motor_torque])
    elements = discover_bond_elements(model).elements
    assert len(elements) == 1
    result = elements[0]
    assert result.kind == "GY"
    coefficients = result.certificate.residual.coefficients
    assert coefficients["current", "voltage"] == -coefficients["angular_velocity", "torque"]
    assert set(coefficients.values()) == {Fraction(-1), Fraction(1)}
    multipliers = {item.equation: item.factors for item in result.certificate.multipliers}
    assert multipliers == {"back_emf": ("current",), "motor_torque": ("angular_velocity",)}


Ratio = Annotated[Quantity, DIMENSIONLESS]


@system
class Transformer(metaclass=Interface):
    primary_voltage: Voltage = field()
    secondary_voltage: Voltage = field()
    primary_current: Current = field()
    secondary_current: Current = field()
    turns_ratio: Ratio = field()
    other_ratio: Ratio = field()


@equation
def voltage_ratio(primary_voltage: Voltage, secondary_voltage: Voltage, turns_ratio: Ratio) -> bool:
    return primary_voltage == turns_ratio * secondary_voltage


@equation
def current_ratio(primary_current: Current, secondary_current: Current, turns_ratio: Ratio) -> bool:
    return secondary_current == turns_ratio * primary_current


@equation
def wrong_current_ratio(primary_current: Current, secondary_current: Current, other_ratio: Ratio) -> bool:
    return secondary_current == other_ratio * primary_current


def test_recognises_transformer_despite_ambiguous_dimensional_pairings() -> None:
    model = Implementation(Transformer, [voltage_ratio, current_ratio])
    report = discover_bond_elements(model)
    assert len(report.elements) == 1
    result = report.elements[0]
    assert result.kind == "TF"
    coefficients = result.certificate.residual.coefficients
    assert set(coefficients) == {
        ("primary_current", "primary_voltage"),
        ("secondary_current", "secondary_voltage"),
    }
    assert set(coefficients.values()) == {Fraction(-1), Fraction(1)}
    assert {item.equation for item in result.certificate.multipliers} == {"voltage_ratio", "current_ratio"}


def test_different_ratios_do_not_prove_transformer_power_balance() -> None:
    model = Implementation(Transformer, [voltage_ratio, wrong_current_ratio])
    assert discover_bond_elements(model).elements == ()


@system
class ParallelJunction(metaclass=Interface):
    voltage: Voltage = field()
    source_current: Current = field()
    first_current: Current = field()
    second_current: Current = field()
    source_power: Power = field()
    first_power: Power = field()
    second_power: Power = field()


@equation
def current_balance(source_current: Current, first_current: Current, second_current: Current) -> bool:
    return source_current == first_current + second_current


@equation
def source_power_product(voltage: Voltage, source_current: Current, source_power: Power) -> bool:
    return source_power == voltage * source_current


@equation
def first_power_product(voltage: Voltage, first_current: Current, first_power: Power) -> bool:
    return first_power == voltage * first_current


@equation
def second_power_product(voltage: Voltage, second_current: Current, second_power: Power) -> bool:
    return second_power == voltage * second_current


def test_shared_voltage_junction_has_exact_power_certificate() -> None:
    model = Implementation(
        ParallelJunction, [current_balance, source_power_product, first_power_product, second_power_product]
    )
    elements = discover_bond_elements(model).elements
    assert len(elements) == 1
    result = elements[0]
    assert result.kind == "0"
    coefficients = result.certificate.residual.coefficients
    assert coefficients["source_current", "voltage"] == -coefficients["first_current", "voltage"]
    assert coefficients["first_current", "voltage"] == coefficients["second_current", "voltage"]
    assert result.certificate.multipliers[0].equation == "current_balance"
    assert result.certificate.multipliers[0].factors == ("voltage",)


@system
class SeriesJunction(metaclass=Interface):
    current: Current = field()
    source_voltage: Voltage = field()
    first_voltage: Voltage = field()
    second_voltage: Voltage = field()
    source_power: Power = field()
    first_power: Power = field()
    second_power: Power = field()


@equation
def voltage_balance(source_voltage: Voltage, first_voltage: Voltage, second_voltage: Voltage) -> bool:
    return source_voltage == first_voltage + second_voltage


@equation
def source_series_power(current: Current, source_voltage: Voltage, source_power: Power) -> bool:
    return source_power == current * source_voltage


@equation
def first_series_power(current: Current, first_voltage: Voltage, first_power: Power) -> bool:
    return first_power == current * first_voltage


@equation
def second_series_power(current: Current, second_voltage: Voltage, second_power: Power) -> bool:
    return second_power == current * second_voltage


def test_shared_current_junction_has_exact_power_certificate() -> None:
    model = Implementation(
        SeriesJunction, [voltage_balance, source_series_power, first_series_power, second_series_power]
    )
    elements = discover_bond_elements(model).elements
    assert len(elements) == 1
    result = elements[0]
    assert result.kind == "1"
    coefficients = result.certificate.residual.coefficients
    assert coefficients["current", "source_voltage"] == -coefficients["current", "first_voltage"]
    assert coefficients["current", "first_voltage"] == coefficients["current", "second_voltage"]
    assert result.certificate.multipliers[0].equation == "voltage_balance"
    assert result.certificate.multipliers[0].factors == ("current",)


def test_unrelated_resistor_equations_do_not_imply_junction_or_conversion() -> None:
    model = Implementation(TwoResistors, [ohm1, ohm2])
    assert discover_bond_elements(model).elements == ()


def test_inspects_motor_power_certificate_across_acausal_plans() -> None:
    model = Implementation(Motor, [back_emf, motor_torque])
    for inputs, outputs in (
        (("motor_constant", "current", "angular_velocity"), ("voltage", "torque")),
        (("motor_constant", "voltage", "torque"), ("current", "angular_velocity")),
    ):
        report = inspect_plan_conservation(model, inputs, outputs)
        checks = tuple(check for check in report.checks if check.origin == "GY")
        assert len(checks) == 1
        assert checks[0].proof == "source_certificate_covered"
        assert checks[0].coverage == "complete"
    partial = inspect_plan_conservation(model, ("motor_constant", "current", "angular_velocity"), ("voltage",))
    checks = tuple(check for check in partial.checks if check.origin == "GY")
    assert len(checks) == 1
    assert checks[0].coverage == "partial"
    assert checks[0].missing_ports == frozenset({"torque"})
    assert checks[0].proof == "not_established"



def test_audit_motor_reports_unavailable_balance_without_changing_result() -> None:
    model = Implementation(Motor, [back_emf, motor_torque])
    inputs = {"motor_constant": 2.0 * (volt * second), "current": 3.0 * ampere}
    report = audit_plan_conservation(model, inputs, "torque")
    assert report.result == 6.0 * (newton * meter)
    assert report.audit_targets == ("angular_velocity", "voltage")
    checks = tuple(check for check in report.checks if check.origin == "GY")
    assert len(checks) == 1
    assert checks[0].assessment.status == "unavailable"
    assert checks[0].assessment.reason
    assert set(report.unavailable) == {"angular_velocity", "voltage"}


def test_audit_motor_evaluates_missing_conjugate_quantity() -> None:
    model = Implementation(Motor, [back_emf, motor_torque])
    inputs = {
        "motor_constant": 2.0 * (volt * second),
        "current": 3.0 * ampere,
        "angular_velocity": 4.0 * (fraction / second),
    }
    report = audit_plan_conservation(model, inputs, "torque")
    assert report.result == 6.0 * (newton * meter)
    assert report.audit_targets == ("voltage",)
    checks = tuple(check for check in report.checks if check.origin == "GY")
    assert len(checks) == 1
    assert checks[0].assessment.status == "satisfied"
    assert checks[0].assessment.relative_error == pytest.approx(0.0, abs=1e-12)
