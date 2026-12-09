"""Discover a coupled electrothermal energy balance without sampling."""

from fractions import Fraction
from typing import Annotated

import pytest

from bilt import Implementation, Interface, Quantity, equation, field, system
from bilt.experimental import (
    assess_conservation,
    assess_expected_conservation,
    assess_homogeneous_invariants,
    discover_conservation,
    discover_homogeneous_invariants,
    discover_power_ports,
    verify_conservation,
)
from bilt.units import ampere, fraction, kilogram, kilojoule, second, volt, watt
from bilt.units.dimensions import CURRENT, DIMENSIONLESS, ENERGY, MASS, POWER, TIME, VOLTAGE

Voltage = Annotated[Quantity, VOLTAGE]
Current = Annotated[Quantity, CURRENT]
MassFlow = Annotated[Quantity, MASS / TIME]
SpecificEnthalpy = Annotated[Quantity, ENERGY / MASS]
Power = Annotated[Quantity, POWER]
Efficiency = Annotated[Quantity, DIMENSIONLESS]
Mass = Annotated[Quantity, MASS]


@system
class Heater(metaclass=Interface):
    voltage: Voltage = field()
    current: Current = field()
    mass_flow: MassFlow = field()
    enthalpy_in: SpecificEnthalpy = field()
    enthalpy_out: SpecificEnthalpy = field()
    heat_loss: Power = field()
    efficiency: Efficiency = field()
    mass_in: Mass = field()
    mass_out: Mass = field()


@equation
def heating(  # noqa: PLR0913, PLR0917
    voltage: Voltage,
    current: Current,
    mass_flow: MassFlow,
    enthalpy_in: SpecificEnthalpy,
    enthalpy_out: SpecificEnthalpy,
    efficiency: Efficiency,
) -> bool:
    return mass_flow * (enthalpy_out - enthalpy_in) == efficiency * voltage * current


@equation
def loss(voltage: Voltage, current: Current, heat_loss: Power, efficiency: Efficiency) -> bool:
    return heat_loss == (1.0 * fraction - efficiency) * voltage * current


@equation
def mass_balance(mass_in: Mass, mass_out: Mass) -> bool:
    return mass_out == mass_in


@equation
def constant_loss(heat_loss: Power) -> bool:
    return heat_loss == 2.0 * watt


def test_discovers_energy_balance_from_complementary_dimensions() -> None:
    model = Implementation(Heater, [heating, loss])
    report = discover_homogeneous_invariants(model, dimension=POWER)
    assert len(report.identities) == 1
    result = report.identities[0]
    assert result.dimension == POWER
    assert result.identity.residual.coefficients == {
        ("current", "voltage"): Fraction(-1),
        ("enthalpy_in", "mass_flow"): Fraction(-1),
        ("enthalpy_out", "mass_flow"): Fraction(1),
        ("heat_loss",): Fraction(1),
    }
    assert result.identity.source_coefficients == {"heating": Fraction(1), "loss": Fraction(1)}
    assert "efficiency" not in report.boundary_ports
    assert not report.skipped_equations


def test_separates_unrelated_physical_dimensions() -> None:
    model = Implementation(Heater, [heating, loss, mass_balance])
    report = discover_homogeneous_invariants(model)
    assert {identity.dimension for identity in report.identities} == {POWER, MASS}
    assert len(discover_homogeneous_invariants(model, dimension=POWER).identities) == 1
    assert discover_homogeneous_invariants(model, dimension=VOLTAGE).identities == ()


def test_missing_heat_equation_does_not_imply_energy_balance() -> None:
    model = Implementation(Heater, [heating])
    assert discover_homogeneous_invariants(model, dimension=POWER).identities == ()


def test_excluded_boundary_flow_must_cancel() -> None:
    model = Implementation(Heater, [heating, loss])
    boundary = frozenset({"voltage", "current", "mass_flow", "enthalpy_in", "enthalpy_out"})
    assert discover_homogeneous_invariants(model, dimension=POWER, boundary_ports=boundary).identities == ()


def test_dimensionful_constant_is_reported_as_unsupported() -> None:
    model = Implementation(Heater, [heating, constant_loss])
    report = discover_homogeneous_invariants(model, dimension=POWER)
    assert report.identities == ()
    assert "dimensionful coefficients" in report.skipped_equations["constant_loss"]


def test_invalid_boundary_field_is_rejected() -> None:
    model = Implementation(Heater, [heating, loss])
    with pytest.raises(ValueError, match="interface fields"):
        discover_homogeneous_invariants(model, boundary_ports=frozenset({"unknown"}))


def _operating_point() -> dict[str, object]:
    return {
        "voltage": 100.0 * volt,
        "current": 10.0 * ampere,
        "mass_flow": 0.1 * (kilogram / second),
        "enthalpy_in": 100.0 * (kilojoule / kilogram),
        "enthalpy_out": 108.0 * (kilojoule / kilogram),
        "efficiency": 0.8 * fraction,
        "mass_in": 5.0 * kilogram,
    }


def test_auto_assesses_all_dimensions_and_derived_quantities() -> None:
    model = Implementation(Heater, [heating, loss, mass_balance])
    report = assess_homogeneous_invariants(model, _operating_point())
    checks = {check.invariant.dimension: check for check in report.checks}
    assert set(checks) == {MASS, POWER}
    power = checks[POWER]
    assert power.status == "satisfied"
    assert power.residual is not None
    assert power.residual.convert_to(watt).value == pytest.approx(0.0, abs=1e-8)
    terms = {term.factors: term.value.convert_to(watt).value for term in power.terms}
    assert terms == pytest.approx(
        {
            ("current", "voltage"): 1000.0,
            ("enthalpy_in", "mass_flow"): 10000.0,
            ("enthalpy_out", "mass_flow"): 10800.0,
            ("heat_loss",): 200.0,
        }
    )
    assert power.sources["heat_loss"] == "computed"
    assert not power.all_supplied
    mass = checks[MASS]
    assert mass.status == "satisfied"
    assert mass.sources["mass_out"] == "computed"


def test_observation_checks_derived_balance_without_feeding_solver() -> None:
    model = Implementation(Heater, [heating, loss, mass_balance])
    report = assess_homogeneous_invariants(model, _operating_point(), observations={"heat_loss": 150.0 * watt})
    checks = {check.invariant.dimension: check for check in report.checks}
    power = checks[POWER]
    assert power.status == "violated"
    assert power.residual is not None
    assert power.residual.convert_to(watt).value == pytest.approx(-50.0)
    assert power.sources["heat_loss"] == "observation"
    assert power.all_supplied
    assert checks[MASS].status == "satisfied"
    assert checks[MASS].sources["mass_out"] == "computed"


def test_unavailable_values_do_not_hide_other_dimensional_checks() -> None:
    model = Implementation(Heater, [heating, loss, mass_balance])
    report = assess_homogeneous_invariants(model, {"mass_in": 5.0 * kilogram})
    checks = {check.invariant.dimension: check for check in report.checks}
    assert checks[MASS].status == "satisfied"
    assert checks[POWER].status == "unavailable"
    assert checks[POWER].reason


def test_observations_cannot_duplicate_inputs() -> None:
    model = Implementation(Heater, [heating, loss])
    with pytest.raises(ValueError, match="duplicate solver inputs"):
        assess_homogeneous_invariants(model, _operating_point(), observations={"voltage": 99.0 * volt})


def test_enthalpy_transport_is_not_assigned_classical_bond_roles() -> None:
    model = Implementation(Heater, [heating, loss])
    candidates = {candidate.factors: candidate for candidate in discover_power_ports(model).candidates}
    assert candidates["current", "voltage"].domain == "electrical"
    for pair in (("enthalpy_in", "mass_flow"), ("enthalpy_out", "mass_flow")):
        candidate = candidates[pair]
        assert candidate.domain is None
        assert candidate.effort is None
        assert candidate.flow is None
        assert candidate.evidence == "derived_identity"


def test_conservation_reuses_heater_balance_and_measurement_provenance() -> None:
    model = Implementation(Heater, [heating, loss, mass_balance])
    discovery = discover_conservation(model)
    assert {balance.dimension for balance in discovery.balances} == {POWER, MASS}
    assert len(discovery.balances) == 2  # noqa: PLR2004
    result = assess_conservation(discovery, _operating_point(), observations={"heat_loss": 150.0 * watt})
    assert result.discovery is discovery
    checks = {check.balance.dimension: check.evaluation for check in result.checks}
    power = checks[POWER]
    assert power.status == "violated"
    assert power.residual is not None
    assert power.residual.convert_to(watt).value == pytest.approx(-50.0)
    assert power.all_supplied
    assert checks[MASS].status == "satisfied"
    assert checks[MASS].sources["mass_out"] == "computed"


@system
class Pipe(metaclass=Interface):
    inlet: MassFlow = field()
    first_face: MassFlow = field()
    second_face: MassFlow = field()
    outlet: MassFlow = field()


@equation
def first_cell(inlet: MassFlow, first_face: MassFlow) -> bool:
    return inlet == first_face


@equation
def middle_cell(first_face: MassFlow, second_face: MassFlow) -> bool:
    return first_face == second_face


@equation
def last_cell(second_face: MassFlow, outlet: MassFlow) -> bool:
    return second_face == outlet


def test_three_cell_pipe_eliminates_internal_faces_at_selected_boundary() -> None:
    model = Implementation(Pipe, [first_cell, middle_cell, last_cell])
    discovery = discover_conservation(model, boundary_ports=frozenset({"inlet", "outlet"}))
    assert len(discovery.balances) == 1
    balance = discovery.balances[0]
    assert balance.dimension == MASS / TIME
    assert balance.required == {"inlet", "outlet"}
    assert balance.certificate.residual.coefficients == {("inlet",): Fraction(1), ("outlet",): Fraction(-1)}
    assert {item.equation for item in balance.certificate.multipliers} == {"first_cell", "middle_cell", "last_cell"}
    assert all(not item.factors for item in balance.certificate.multipliers)
    unit = kilogram / second
    report = assess_conservation(discovery, {"inlet": 3.0 * unit})
    assert report.checks[0].evaluation.status == "satisfied"
    assert report.checks[0].evaluation.sources["outlet"] == "computed"
    report = assess_conservation(
        discovery, {"inlet": 3.0 * unit}, observations={"outlet": 2.0 * unit}, compute_missing=False
    )
    assert report.checks[0].evaluation.status == "violated"
    assert report.checks[0].evaluation.all_supplied


def test_pipe_missing_cell_does_not_prove_boundary_balance() -> None:
    model = Implementation(Pipe, [first_cell, last_cell])
    discovery = discover_conservation(model, boundary_ports=frozenset({"inlet", "outlet"}))
    assert discovery.balances == ()


@system
class Reactor(metaclass=Interface):
    reactant_in: MassFlow = field()
    reactant_out: MassFlow = field()
    product_out: MassFlow = field()
    conversion_rate: MassFlow = field()


@equation
def reactant_balance(reactant_in: MassFlow, reactant_out: MassFlow, conversion_rate: MassFlow) -> bool:
    return reactant_in == reactant_out + conversion_rate


@equation
def product_balance(product_out: MassFlow, conversion_rate: MassFlow) -> bool:
    return product_out == conversion_rate


def test_reactor_mass_balance_eliminates_internal_conversion() -> None:
    model = Implementation(Reactor, [reactant_balance, product_balance])
    discovery = discover_conservation(model, boundary_ports=frozenset({"reactant_in", "reactant_out", "product_out"}))
    assert len(discovery.balances) == 1
    balance = discovery.balances[0]
    assert balance.dimension == MASS / TIME
    unit = kilogram / second
    report = assess_conservation(
        discovery, {"reactant_in": 5.0 * unit, "reactant_out": 2.0 * unit}, observations={"product_out": 3.0 * unit}
    )
    assert report.checks[0].evaluation.status == "satisfied"
    assert report.checks[0].evaluation.all_supplied


@equation
def leaky_middle_cell(first_face: MassFlow, second_face: MassFlow) -> bool:
    return second_face == 0.5 * fraction * first_face


def test_pipe_expected_law_detects_solvable_mass_loss() -> None:
    model = Implementation(Pipe, [first_cell, leaky_middle_cell, last_cell])
    discovery = discover_conservation(model, boundary_ports=frozenset({"inlet", "outlet"}))
    assert len(discovery.balances) == 1
    actual = discovery.balances[0].certificate.residual.coefficients
    assert -actual["inlet",] / actual["outlet",] == Fraction(1, 2)
    inputs = {"inlet": 10.0 * (kilogram / second)}
    assert assess_conservation(discovery, inputs).checks[0].evaluation.status == "satisfied"
    expected = verify_conservation(discovery, dimension=MASS / TIME, coefficients={("inlet",): 1, ("outlet",): -1})
    assert expected.status == "unproven"
    check = assess_expected_conservation(expected, inputs)
    assert check.status == "violated"
    assert check.residual is not None
    assert check.residual.convert_to(kilogram / second).value == pytest.approx(5.0)


def test_expected_law_combines_discovered_pipe_identities() -> None:
    model = Implementation(Pipe, [first_cell, middle_cell, last_cell])
    # Keep internal faces in the discovery boundary: no one returned identity
    # need be the global balance. Verify by combining the discovered span.
    discovery = discover_conservation(model)
    expected = verify_conservation(discovery, dimension=MASS / TIME, coefficients={("inlet",): 1, ("outlet",): -1})
    assert expected.status == "proven"
    assert expected.certificate is not None
    assert {item.equation for item in expected.certificate.multipliers} == {"first_cell", "middle_cell", "last_cell"}
    assert assess_expected_conservation(expected, {"inlet": 10.0 * (kilogram / second)}).status == "satisfied"


def test_missing_pipe_equation_is_unproven_not_violated() -> None:
    model = Implementation(Pipe, [first_cell, last_cell])
    discovery = discover_conservation(model, boundary_ports=frozenset({"inlet", "outlet"}))
    expected = verify_conservation(discovery, dimension=MASS / TIME, coefficients={("inlet",): 1, ("outlet",): -1})
    assert expected.status == "unproven"
    assert assess_expected_conservation(expected, {"inlet": 1.0 * (kilogram / second)}).status == "unavailable"


@equation
def wrong_product_balance(product_out: MassFlow, conversion_rate: MassFlow) -> bool:
    return product_out == 0.5 * fraction * conversion_rate


def test_reactor_expected_mass_law_detects_wrong_product_yield() -> None:
    model = Implementation(Reactor, [reactant_balance, wrong_product_balance])
    discovery = discover_conservation(model, boundary_ports=frozenset({"reactant_in", "reactant_out", "product_out"}))
    assert len(discovery.balances) == 1
    actual = discovery.balances[0].certificate.residual.coefficients
    assert actual["reactant_in",] == -actual["reactant_out",]
    assert -actual["reactant_in",] / actual["product_out",] == Fraction(1, 2)
    unit = kilogram / second
    inputs = {"reactant_in": 5.0 * unit, "reactant_out": 1.0 * unit}
    assert assess_conservation(discovery, inputs).checks[0].evaluation.status == "satisfied"
    expected = verify_conservation(
        discovery,
        dimension=MASS / TIME,
        coefficients={("reactant_in",): 1, ("reactant_out",): -1, ("product_out",): -1},
    )
    assert expected.status == "unproven"
    check = assess_expected_conservation(expected, inputs)
    assert check.status == "violated"
    assert check.residual is not None
    assert check.residual.convert_to(unit).value == pytest.approx(2.0)


@equation
def underreported_heat_loss(voltage: Voltage, current: Current, heat_loss: Power, efficiency: Efficiency) -> bool:
    return heat_loss == 0.5 * fraction * (1.0 * fraction - efficiency) * voltage * current


def test_heater_expected_law_distinguishes_legitimate_heat_loss() -> None:
    coefficients: dict[tuple[str, ...], int | Fraction] = {
        ("current", "voltage"): -1,
        ("enthalpy_in", "mass_flow"): -1,
        ("enthalpy_out", "mass_flow"): 1,
        ("heat_loss",): 1,
    }
    model = Implementation(Heater, [heating, loss, mass_balance])
    expected = verify_conservation(
        discover_conservation(model, dimension=POWER), dimension=POWER, coefficients=coefficients
    )
    assert expected.status == "proven"
    assert assess_expected_conservation(expected, _operating_point()).status == "satisfied"

    wrong = Implementation(Heater, [heating, underreported_heat_loss, mass_balance])
    discovery = discover_conservation(wrong, dimension=POWER)
    assert len(discovery.balances) == 1
    assert assess_conservation(discovery, _operating_point()).checks[0].evaluation.status == "satisfied"
    expected = verify_conservation(discovery, dimension=POWER, coefficients=coefficients)
    assert expected.status == "unproven"
    check = assess_expected_conservation(expected, _operating_point())
    assert check.status == "violated"
    assert check.residual is not None
    assert check.residual.convert_to(watt).value == pytest.approx(-100.0)
