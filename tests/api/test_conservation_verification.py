"""Preview conservation certificates and independent operating-point checks."""

from fractions import Fraction
from typing import Annotated

import pytest

from bilt import Implementation, Interface, Quantity, equation, field, preview, system
from bilt.core._model_residuals import scalar_polynomial_residuals
from bilt.errors import BiltPreviewError
from bilt.symbolic._algebra._polynomial import Polynomial
from bilt.units import ampere, fraction, kilogram, kilojoule, second, volt, watt
from bilt.units.dimensions import CURRENT, DIMENSIONLESS, ENERGY, MASS, POWER, TIME, VOLTAGE
from bilt.verification import assess_expected_conservation, discover_conservation, verify_conservation

Voltage = Annotated[Quantity, VOLTAGE]
Current = Annotated[Quantity, CURRENT]
MassFlow = Annotated[Quantity, MASS / TIME]
SpecificEnthalpy = Annotated[Quantity, ENERGY / MASS]
Power = Annotated[Quantity, POWER]
Efficiency = Annotated[Quantity, DIMENSIONLESS]


@system
class Heater(metaclass=Interface):
    voltage: Voltage = field()
    current: Current = field()
    mass_flow: MassFlow = field()
    enthalpy_in: SpecificEnthalpy = field()
    enthalpy_out: SpecificEnthalpy = field()
    heat_loss: Power = field()
    efficiency: Efficiency = field()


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
def wrong_loss(voltage: Voltage, current: Current, heat_loss: Power, efficiency: Efficiency) -> bool:
    return heat_loss == 0.5 * (1.0 * fraction - efficiency) * voltage * current


POWER_LAW: dict[tuple[str, ...], int] = {
    ("current", "voltage"): 1,
    ("enthalpy_in", "mass_flow"): 1,
    ("enthalpy_out", "mass_flow"): -1,
    ("heat_loss",): -1,
}


def _inputs() -> dict[str, object]:
    return {
        "voltage": 100.0 * volt,
        "current": 10.0 * ampere,
        "mass_flow": 0.1 * (kilogram / second),
        "enthalpy_in": 100.0 * (kilojoule / kilogram),
        "efficiency": 0.8 * fraction,
    }


def test_heater_discovers_and_proves_energy_conservation() -> None:
    model = Implementation(Heater, [heating, loss])
    with preview("mathematical_verification"):
        discovery = discover_conservation(model, dimension=POWER)
        verification = verify_conservation(discovery, dimension=POWER, coefficients=POWER_LAW)
        assessment = assess_expected_conservation(verification, _inputs())
    assert len(discovery.balances) == 1
    assert "efficiency" not in discovery.boundary_ports
    assert verification.status == "proven"
    assert verification.equation_weights == {"heating": Fraction(-1), "loss": Fraction(-1)}
    assert assessment.status == "satisfied"
    assert assessment.sources["heat_loss"] == "computed"
    assert assessment.residual is not None
    assert assessment.residual.convert_to(watt).value == pytest.approx(0.0, abs=1e-8)
    # Independently replay the certificate against the original equation residuals.
    groups, _ = scalar_polynomial_residuals(model, dimension=POWER)
    assert verification.equation_weights is not None
    terms: dict[tuple[str, ...], Fraction] = {}
    for name, polynomial in groups[POWER]:
        weight = verification.equation_weights.get(name, Fraction())
        for term, coefficient in polynomial.coefficients.items():
            terms[term] = terms.get(term, Fraction()) + weight * coefficient
    assert Polynomial(terms).coefficients == verification.residual.coefficients


def test_wrong_but_solvable_heater_violates_expected_law() -> None:
    model = Implementation(Heater, [heating, wrong_loss])
    with preview("mathematical_verification"):
        discovery = discover_conservation(model, dimension=POWER)
        verification = verify_conservation(discovery, dimension=POWER, coefficients=POWER_LAW)
        assessment = assess_expected_conservation(verification, _inputs())
    assert discovery.balances
    assert verification.status == "unproven"
    assert assessment.status == "violated"
    assert assessment.residual is not None
    assert assessment.residual.convert_to(watt).value == pytest.approx(100.0)
    assert assessment.sources["heat_loss"] == "computed"


def test_observation_is_not_fed_into_model() -> None:
    model = Implementation(Heater, [heating, loss])
    with preview("mathematical_verification"):
        discovery = discover_conservation(model, dimension=POWER)
        verification = verify_conservation(discovery, dimension=POWER, coefficients=POWER_LAW)
        assessment = assess_expected_conservation(verification, _inputs(), observations={"heat_loss": 150.0 * watt})
    assert verification.status == "proven"
    assert assessment.status == "violated"
    assert assessment.sources["heat_loss"] == "observation"
    assert assessment.residual is not None
    assert assessment.residual.convert_to(watt).value == pytest.approx(50.0)


@system
class Pipe(metaclass=Interface):
    inlet: MassFlow = field()
    internal: MassFlow = field()
    outlet: MassFlow = field()


@equation
def first_cell(inlet: MassFlow, internal: MassFlow) -> bool:
    return inlet == internal


@equation
def last_cell(internal: MassFlow, outlet: MassFlow) -> bool:
    return internal == outlet


def test_internal_mass_flow_eliminated() -> None:
    model = Implementation(Pipe, [first_cell, last_cell])
    with preview("mathematical_verification"):
        discovery = discover_conservation(model, boundary_ports=frozenset({"inlet", "outlet"}))
        verification = verify_conservation(
            discovery, dimension=MASS / TIME, coefficients={("inlet",): 1, ("outlet",): -1}
        )
        assessment = assess_expected_conservation(verification, {"inlet": 3.0 * kilogram / second})
    assert verification.status == "proven"
    assert verification.equation_weights == {"first_cell": Fraction(1), "last_cell": Fraction(1)}
    assert assessment.status == "satisfied"
    assert assessment.sources["outlet"] == "computed"


def test_opt_in_and_dimension_validation() -> None:
    model = Implementation(Heater, [heating, loss])
    with pytest.raises(BiltPreviewError, match="mathematical_verification"):
        discover_conservation(model)
    discovery = discover_conservation(model, preview=True)
    with pytest.raises(BiltPreviewError, match="mathematical_verification"):
        verify_conservation(discovery, dimension=POWER, coefficients=POWER_LAW)
    with pytest.raises(ValueError, match="homogeneous"):
        verify_conservation(discovery, dimension=POWER, coefficients={("voltage",): 1}, preview=True)


def test_assessment_requires_opt_in_and_reports_missing_values() -> None:
    model = Implementation(Heater, [heating, loss])
    discovery = discover_conservation(model, preview=True)
    verification = verify_conservation(discovery, dimension=POWER, coefficients=POWER_LAW, preview=True)
    with pytest.raises(BiltPreviewError, match="mathematical_verification"):
        assess_expected_conservation(verification, _inputs())
    result = assess_expected_conservation(verification, _inputs(), compute_missing=False, preview=True)
    assert result.status == "unavailable"
    assert result.reason is not None
    assert "heat_loss" in result.reason
