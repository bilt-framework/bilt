"""Numerical assessment of dimensioned polynomial residuals, independent of discovery."""

from fractions import Fraction
from typing import Annotated

import pytest

from bilt import PYTHON_BACKEND, Implementation, Interface, Quantity, equation, field, system
from bilt.core._balance_evaluation import evaluate_balance
from bilt.core._system._scalar_diagnostics import collect_operating_values
from bilt.symbolic._algebra._polynomial import Polynomial
from bilt.units import ampere, kilogram, kilowatt, volt, watt
from bilt.units.dimensions import CURRENT, POWER, VOLTAGE

Voltage = Annotated[Quantity, VOLTAGE]
Current = Annotated[Quantity, CURRENT]
Power = Annotated[Quantity, POWER]

POWER_BALANCE = Polynomial({("current", "voltage"): Fraction(1), ("heat",): Fraction(-1)})


@system
class Heater(metaclass=Interface):
    voltage: Voltage = field()
    current: Current = field()
    heat: Power = field()


@equation
def heating(voltage: Voltage, current: Current, heat: Power) -> bool:
    return heat == voltage * current


def test_assesses_computed_balance_in_coherent_units() -> None:
    implementation = Implementation(Heater, [heating])
    values, sources, errors = collect_operating_values(
        implementation, {"voltage": 100.0 * volt, "current": 10.0 * ampere}, {"heat"}, None, PYTHON_BACKEND
    )
    report = evaluate_balance(implementation, POWER, POWER_BALANCE, values, sources=sources, errors=errors, rtol=1e-9)
    assert report.status == "satisfied"
    assert report.residual is not None
    assert report.residual.convert_to(watt).value == pytest.approx(0.0)
    assert report.relative_error == pytest.approx(0.0)
    assert report.sources["heat"] == "computed"
    assert not report.all_supplied
    contributions = {term.factors: term.contribution.convert_to(watt).value for term in report.terms}
    assert contributions == pytest.approx({("current", "voltage"): 1000.0, ("heat",): -1000.0})


def test_assesses_observation_with_units_and_relative_error() -> None:
    implementation = Implementation(Heater, [heating])
    report = evaluate_balance(
        implementation,
        POWER,
        POWER_BALANCE,
        {"voltage": 100.0 * volt, "current": 10.0 * ampere, "heat": 0.95 * kilowatt},
        sources={"voltage": "input", "current": "input", "heat": "observation"},
        errors={},
        rtol=1e-9,
    )
    assert report.status == "violated"
    assert report.residual is not None
    assert report.residual.convert_to(watt).value == pytest.approx(50.0)
    assert report.relative_error == pytest.approx(50.0 / 1950.0)
    assert report.all_supplied
    assert report.sources["heat"] == "observation"


def test_missing_value_retains_reason_and_available_provenance() -> None:
    implementation = Implementation(Heater, [heating])
    report = evaluate_balance(
        implementation,
        POWER,
        POWER_BALANCE,
        {"voltage": 100.0 * volt, "current": 10.0 * ampere},
        sources={"voltage": "input", "current": "input"},
        errors={"heat": "Additional computation disabled."},
        rtol=1e-9,
    )
    assert report.status == "unavailable"
    assert report.reason == "heat: Additional computation disabled."
    assert report.residual is None
    assert report.relative_error is None
    assert report.terms == ()
    assert not report.all_supplied
    assert report.sources == {"voltage": "input", "current": "input"}


def test_invalid_input_dimension_is_reported_as_unavailable() -> None:
    implementation = Implementation(Heater, [heating])
    report = evaluate_balance(
        implementation,
        POWER,
        POWER_BALANCE,
        {"voltage": 100.0 * volt, "current": 10.0 * ampere, "heat": 1.0 * kilogram},
        sources={"voltage": "input", "current": "input", "heat": "observation"},
        errors={},
        rtol=1e-9,
    )
    assert report.status == "unavailable"
    assert report.reason
    assert report.residual is None


def test_zero_scale_has_zero_relative_error() -> None:
    implementation = Implementation(Heater, [heating])
    report = evaluate_balance(
        implementation,
        POWER,
        POWER_BALANCE,
        {"voltage": 0.0 * volt, "current": 0.0 * ampere, "heat": 0.0 * watt},
        sources={"voltage": "input", "current": "input", "heat": "observation"},
        errors={},
        rtol=0.0,
    )
    assert report.status == "satisfied"
    assert report.relative_error == pytest.approx(0.0)
