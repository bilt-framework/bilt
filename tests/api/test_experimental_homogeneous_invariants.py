"""Discover a coupled electrothermal energy balance without sampling."""

from fractions import Fraction
from typing import Annotated

import pytest

from bilt import Implementation, Interface, Quantity, equation, field, system
from bilt.experimental import assess_homogeneous_invariants, discover_homogeneous_invariants, discover_power_ports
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
