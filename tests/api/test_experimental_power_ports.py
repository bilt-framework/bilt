"""Power-port candidates from ordinary acausal equations and dimensions."""

from fractions import Fraction
from typing import Annotated

import pytest

from bilt import Implementation, Interface, Quantity, equation, field, system
from bilt.experimental import (
    assess_conservation,
    assess_expected_conservation,
    assess_power_ports,
    discover_bond_elements,
    discover_conservation,
    discover_power_ports,
    project_bond_plan,
    project_conservation_plan,
    verify_conservation,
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


@pytest.mark.parametrize(
    ("inputs", "outputs", "expected"),
    (
        (
            ("current", "angular_velocity", "motor_constant"),
            ("voltage", "torque"),
            {"electrical": "effort_produced", "rotational": "effort_produced"},
        ),
        (
            ("voltage", "torque", "motor_constant"),
            ("current", "angular_velocity"),
            {"electrical": "flow_produced", "rotational": "flow_produced"},
        ),
        (
            ("voltage", "current", "motor_constant"),
            ("angular_velocity", "torque"),
            {"electrical": "undetermined", "rotational": "undetermined"},
        ),
    ),
)
def test_motor_projection_tracks_acausal_joint_plan(
    inputs: tuple[str, ...], outputs: tuple[str, ...], expected: dict[str, str]
) -> None:
    model = Implementation(Motor, [back_emf, motor_torque])
    report = project_bond_plan(model, inputs=inputs, outputs=outputs)
    assert len(report.elements) == 1
    element = report.elements[0]
    assert element.element.kind == "GY"
    assert element.certificate_available
    assert element.used_source_equations == {"back_emf", "motor_torque"}
    assert {port.port.domain: port.causal_hint for port in element.ports} == expected
    assert {name for block in report.blocks for name in block.outputs} == set(outputs)
    assert all(not block.is_coupled for block in report.blocks)


def test_motor_projection_does_not_expand_a_minimal_target() -> None:
    model = Implementation(Motor, [back_emf, motor_torque])
    report = project_bond_plan(model, inputs=("current", "angular_velocity", "motor_constant"), outputs="voltage")
    element = report.elements[0]
    assert element.missing_quantities == {"torque"}
    assert not element.certificate_available
    assert element.used_source_equations == {"back_emf"}
    ports = {port.port.domain: port for port in element.ports}
    assert ports["electrical"].effort.status == "computed"
    assert ports["rotational"].effort.status == "outside_plan"
    assert ports["rotational"].causal_hint == "undetermined"
    assert len(report.blocks) == 1
    assert report.blocks[0].outputs == {"voltage"}


def test_projection_of_supplied_target_does_not_construct_a_plan() -> None:
    model = Implementation(Motor, [back_emf, motor_torque])
    report = project_bond_plan(model, inputs=("voltage", "current", "torque", "angular_velocity"), outputs="voltage")
    assert report.blocks == ()
    assert report.elements[0].certificate_available
    assert report.elements[0].used_source_equations == frozenset()
    assert all(port.causal_hint == "undetermined" for port in report.elements[0].ports)


@equation
def equal_currents(first_current: Current, second_current: Current) -> bool:
    return first_current == second_current


def test_projection_retains_coupled_junction_without_assigning_directions() -> None:
    model = Implementation(
        ParallelJunction,
        [current_balance, equal_currents, source_power_product, first_power_product, second_power_product],
    )
    report = project_bond_plan(model, inputs=("source_current", "voltage"), outputs="first_current")
    element = next(item for item in report.elements if item.element.kind == "0")
    assert element.certificate_available
    assert len(report.blocks) == 1
    block = report.blocks[0]
    assert block.is_coupled
    assert block.outputs == {"first_current", "second_current"}
    assert set(block.equations) == {"current_balance", "equal_currents"}
    assert element.used_source_equations == {"current_balance"}
    ports = {port.flow.name: port for port in element.ports}
    assert ports["first_current"].flow.status == "coupled"
    assert ports["second_current"].flow.block == block
    assert all(port.causal_hint == "undetermined" for port in element.ports)


def test_unified_conservation_retains_motor_certificate_and_plan_coverage() -> None:
    model = Implementation(Motor, [back_emf, motor_torque])
    discovery = discover_conservation(model, dimension=POWER)
    assert len(discovery.balances) == 1
    balance = discovery.balances[0]
    assert balance.evidence == "bond"
    assert balance.required == {"current", "voltage", "angular_velocity", "torque"}
    assert {item.equation: item.factors for item in balance.certificate.multipliers} == {
        "back_emf": ("current",),
        "motor_torque": ("angular_velocity",),
    }
    inputs = ("current", "angular_velocity", "motor_constant")
    plan = project_conservation_plan(discovery, inputs=inputs, outputs="voltage")
    assert plan.additional_targets == {"torque"}
    assert plan.coverage[0].computed == {"voltage"}
    assert not plan.coverage[0].complete
    full_plan = project_conservation_plan(discovery, inputs=inputs, outputs=("voltage", "torque"))
    assert full_plan.coverage[0].complete
    assert not full_plan.additional_targets


def test_unified_conservation_assessment_can_disable_additional_solves() -> None:
    model = Implementation(Motor, [back_emf, motor_torque])
    discovery = discover_conservation(model, dimension=POWER)
    inputs = {
        "motor_constant": 2.0 * (volt * second),
        "current": 3.0 * ampere,
        "angular_velocity": 4.0 * (fraction / second),
    }
    partial = assess_conservation(discovery, inputs, compute_missing=False).checks[0].evaluation
    assert partial.status == "unavailable"
    assert partial.reason is not None
    assert "Additional computation disabled" in partial.reason
    computed = assess_conservation(discovery, inputs).checks[0].evaluation
    assert computed.status == "satisfied"
    assert not computed.all_supplied
    assert computed.sources["torque"] == "computed"
    observed = (
        assess_conservation(
            discovery,
            inputs | {"voltage": 8.0 * volt},
            observations={"torque": 5.0 * (newton * meter)},
            compute_missing=False,
        )
        .checks[0]
        .evaluation
    )
    assert observed.status == "violated"
    assert observed.all_supplied
    assert observed.sources["torque"] == "observation"
    assert observed.residual is not None
    assert abs(observed.residual.convert_to(watt).value) == pytest.approx(4.0)


def test_conservation_boundary_applies_to_lifted_certificates() -> None:
    model = Implementation(Motor, [back_emf, motor_torque])
    discovery = discover_conservation(
        model, dimension=POWER, boundary_ports=frozenset({"voltage", "current", "torque"})
    )
    assert discovery.balances == ()


@equation
def wrong_motor_torque(torque: Torque, motor_constant: MotorConstant, current: Current) -> bool:
    return torque == 0.5 * fraction * motor_constant * current


def test_expected_motor_power_law_uses_lifted_proof_and_detects_mismatch() -> None:
    inputs = {
        "motor_constant": 2.0 * (volt * second),
        "current": 3.0 * ampere,
        "angular_velocity": 4.0 * (fraction / second),
    }
    coefficients: dict[tuple[str, ...], int | Fraction] = {
        ("current", "voltage"): 1,
        ("angular_velocity", "torque"): -1,
    }
    model = Implementation(Motor, [back_emf, motor_torque])
    expected = verify_conservation(
        discover_conservation(model, dimension=POWER), dimension=POWER, coefficients=coefficients
    )
    assert expected.status == "proven"
    assert expected.certificate is not None
    assert {item.equation: item.factors for item in expected.certificate.multipliers} == {
        "back_emf": ("current",),
        "motor_torque": ("angular_velocity",),
    }
    assert assess_expected_conservation(expected, inputs).status == "satisfied"

    wrong = Implementation(Motor, [back_emf, wrong_motor_torque])
    discovery = discover_conservation(wrong, dimension=POWER)
    assert discovery.balances == ()
    expected = verify_conservation(discovery, dimension=POWER, coefficients=coefficients)
    assert expected.status == "unproven"
    check = assess_expected_conservation(expected, inputs)
    assert check.status == "violated"
    assert check.residual is not None
    assert check.residual.convert_to(watt).value == pytest.approx(12.0)
