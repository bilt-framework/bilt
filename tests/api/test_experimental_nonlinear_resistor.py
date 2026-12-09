"""A nonlinear dissipative resistor with an exact electrothermal balance.

The constitutive law is cubic, but the steady-state energy identity is
independent of that law. Keep the dissipation internal to the boundary.
"""

from fractions import Fraction
from typing import Annotated

import pytest

from bilt import Implementation, Interface, Quantity, equation, field, system
from bilt.experimental import (
    assess_conservation,
    assess_expected_conservation,
    discover_conservation,
    project_conservation_plan,
    verify_conservation,
)
from bilt.units import ampere, fraction, volt, watt
from bilt.units.dimensions import CURRENT, POWER, RESISTANCE, VOLTAGE

Voltage = Annotated[Quantity, VOLTAGE]
Current = Annotated[Quantity, CURRENT]
Resistance = Annotated[Quantity, RESISTANCE]
CubicCoefficient = Annotated[Quantity, VOLTAGE / CURRENT**3]
Power = Annotated[Quantity, POWER]

BOUNDARY = frozenset({"voltage", "current", "heat_out"})


@system
class NonlinearResistor(metaclass=Interface):
    voltage: Voltage = field()
    current: Current = field()
    resistance: Resistance = field()
    cubic_coefficient: CubicCoefficient = field()
    dissipated_power: Power = field()
    heat_out: Power = field()
    ambient_heat: Power = field()


@equation
def nonlinear_resistance(
    voltage: Voltage, current: Current, resistance: Resistance, cubic_coefficient: CubicCoefficient
) -> bool:
    return voltage == resistance * current + cubic_coefficient * current**3


@equation
def joule_heating(voltage: Voltage, current: Current, dissipated_power: Power) -> bool:
    return dissipated_power == voltage * current


@equation
def heat_rejection(dissipated_power: Power, heat_out: Power) -> bool:
    return heat_out == dissipated_power


def test_nonlinear_resistor_discovers_boundary_power_balance() -> None:
    model = Implementation(NonlinearResistor, [nonlinear_resistance, joule_heating, heat_rejection])
    discovery = discover_conservation(model, dimension=POWER, boundary_ports=BOUNDARY)
    assert len(discovery.balances) == 1
    balance = discovery.balances[0]
    assert balance.required == BOUNDARY
    coefficients = balance.certificate.residual.coefficients
    assert set(coefficients) == {("current", "voltage"), ("heat_out",)}
    assert coefficients["current", "voltage"] == -coefficients["heat_out",]
    assert set(coefficients.values()) == {Fraction(-1), Fraction(1)}
    assert {item.equation for item in balance.certificate.multipliers} == {"joule_heating", "heat_rejection"}
    assert all(not item.factors for item in balance.certificate.multipliers)

    # The constitutive relation is not needed for the conservation proof.
    without_law = Implementation(NonlinearResistor, [joule_heating, heat_rejection])
    assert discover_conservation(without_law, dimension=POWER, boundary_ports=BOUNDARY).balances == discovery.balances

    # Without the heat rejection equation, there is no boundary identity.
    incomplete = Implementation(NonlinearResistor, [nonlinear_resistance, joule_heating])
    assert discover_conservation(incomplete, dimension=POWER, boundary_ports=BOUNDARY).balances == ()


@pytest.mark.parametrize(
    ("current", "cubic", "expected_voltage", "expected_heat"),
    ((2.0, 0.0, 4.0, 8.0), (2.0, 1.0, 12.0, 24.0), (-2.0, 1.0, -12.0, 24.0)),
)
def test_nonlinear_resistor_assessment(
    current: float, cubic: float, expected_voltage: float, expected_heat: float
) -> None:
    model = Implementation(NonlinearResistor, [nonlinear_resistance, joule_heating, heat_rejection])
    discovery = discover_conservation(model, dimension=POWER, boundary_ports=BOUNDARY)
    inputs = {
        "current": current * ampere,
        "resistance": 2.0 * (volt / ampere),
        "cubic_coefficient": cubic * (volt / ampere**3),
    }
    check = assess_conservation(discovery, inputs).checks[0].evaluation
    assert check.status == "satisfied"
    assert check.sources == {"current": "input", "voltage": "computed", "heat_out": "computed"}
    terms = {term.factors: abs(term.value.convert_to(watt).value) for term in check.terms}
    assert terms == pytest.approx({("current", "voltage"): expected_heat, ("heat_out",): expected_heat})

    # Supply independent measurements instead of feeding them into the solver.
    measured = (
        assess_conservation(
            discovery,
            inputs,
            observations={"voltage": expected_voltage * volt, "heat_out": (expected_heat - 1.0) * watt},
            compute_missing=False,
        )
        .checks[0]
        .evaluation
    )
    assert measured.status == "violated"
    assert measured.all_supplied
    assert measured.residual is not None
    assert abs(measured.residual.convert_to(watt).value) == pytest.approx(1.0)


def test_nonlinear_resistor_plan_keeps_conservation_coverage_separate() -> None:
    model = Implementation(NonlinearResistor, [nonlinear_resistance, joule_heating, heat_rejection])
    discovery = discover_conservation(model, dimension=POWER, boundary_ports=BOUNDARY)
    inputs = ("current", "resistance", "cubic_coefficient")
    minimal = project_conservation_plan(discovery, inputs=inputs, outputs="voltage")
    assert minimal.coverage[0].computed == {"voltage"}
    assert minimal.additional_targets == {"heat_out"}
    full = project_conservation_plan(discovery, inputs=inputs, outputs=("voltage", "heat_out"))
    assert full.coverage[0].complete
    assert not full.additional_targets


@equation
def missing_heat(dissipated_power: Power, heat_out: Power) -> bool:
    return heat_out == 0.5 * fraction * dissipated_power


@equation
def excess_heat(dissipated_power: Power, heat_out: Power) -> bool:
    return heat_out == 1.5 * fraction * dissipated_power


@equation
def ambient_rejection(dissipated_power: Power, ambient_heat: Power) -> bool:
    return ambient_heat == 0.5 * fraction * dissipated_power


def _resistor_inputs() -> dict[str, object]:
    return {
        "current": 2.0 * ampere,
        "resistance": 2.0 * (volt / ampere),
        "cubic_coefficient": 1.0 * (volt / ampere**3),
    }


@pytest.mark.parametrize(
    ("ratio", "expected_status", "expected_residual"),
    (
        (Fraction(1), "proven", 0.0),
        (Fraction(1, 2), "unproven", -12.0),
        (Fraction(3, 2), "unproven", 12.0),
    ),
)
def test_expected_resistor_law_is_not_the_discovered_identity(
    ratio: Fraction, expected_status: str, expected_residual: float
) -> None:
    rejection = {Fraction(1): heat_rejection, Fraction(1, 2): missing_heat, Fraction(3, 2): excess_heat}[ratio]
    model = Implementation(NonlinearResistor, [nonlinear_resistance, joule_heating, rejection])
    discovery = discover_conservation(model, dimension=POWER, boundary_ports=BOUNDARY)
    assert len(discovery.balances) == 1
    actual = discovery.balances[0].certificate.residual.coefficients
    assert -actual["current", "voltage"] / actual["heat_out",] == ratio
    assert assess_conservation(discovery, _resistor_inputs()).checks[0].evaluation.status == "satisfied"

    expected = verify_conservation(
        discovery, dimension=POWER, coefficients={("heat_out",): 1, ("current", "voltage"): -1}
    )
    assert expected.status == expected_status
    check = assess_expected_conservation(expected, _resistor_inputs())
    assert check.status == ("satisfied" if expected_status == "proven" else "violated")
    assert check.residual is not None
    assert check.residual.convert_to(watt).value == pytest.approx(expected_residual)
    assert check.sources["heat_out"] == "computed"

    # Even an incorrect model can satisfy the law at a zero-power operating point.
    zero = assess_expected_conservation(expected, _resistor_inputs() | {"current": 0.0 * ampere})
    assert zero.status == "satisfied"
    assert expected.status == expected_status


def test_expected_resistor_law_accounts_for_additional_heat_outlet() -> None:
    model = Implementation(NonlinearResistor, [nonlinear_resistance, joule_heating, missing_heat, ambient_rejection])
    discovery = discover_conservation(model, dimension=POWER, boundary_ports=BOUNDARY | {"ambient_heat"})
    partial = verify_conservation(
        discovery, dimension=POWER, coefficients={("heat_out",): 1, ("current", "voltage"): -1}
    )
    assert partial.status == "unproven"
    assert assess_expected_conservation(partial, _resistor_inputs()).status == "violated"
    complete = verify_conservation(
        discovery,
        dimension=POWER,
        coefficients={("heat_out",): 1, ("ambient_heat",): 1, ("current", "voltage"): -1},
    )
    assert complete.status == "proven"
    assert complete.certificate is not None
    assert {item.equation for item in complete.certificate.multipliers} == {
        "joule_heating",
        "missing_heat",
        "ambient_rejection",
    }
    assert assess_expected_conservation(complete, _resistor_inputs()).status == "satisfied"
    assert assess_expected_conservation(complete, _resistor_inputs(), compute_missing=False).status == "unavailable"
    measured = assess_expected_conservation(
        complete,
        _resistor_inputs(),
        observations={"voltage": 12.0 * volt, "heat_out": 12.0 * watt, "ambient_heat": 11.0 * watt},
        compute_missing=False,
    )
    assert measured.status == "violated"
    assert measured.all_supplied
    assert measured.residual is not None
    assert measured.residual.convert_to(watt).value == pytest.approx(-1.0)
