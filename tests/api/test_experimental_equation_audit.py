"""Experiments: checking equations without adding them to the solver."""

from typing import Annotated

import pytest

from bilt import Implementation, Interface, equation, field, system
from bilt.experimental import audit_equations
from bilt.units import Quantity, kilowatt, watt
from bilt.units.dimensions import POWER

Power = Annotated[Quantity, POWER]


@system
class Converter(metaclass=Interface):
    power_in: float = field()
    efficiency: float = field()
    power_out: float = field()
    heat: float = field()


@equation
def efficiency(power_in: float, efficiency: float, power_out: float) -> bool:
    return power_out == efficiency * power_in


@equation
def losses(power_in: float, efficiency: float, heat: float) -> bool:
    return heat == (1 - efficiency) * power_in


MODEL = Implementation(Converter, [efficiency, losses])


def test_expands_plan_to_calculate_missing_heat() -> None:
    report = audit_equations(MODEL, {"power_in": 100.0, "efficiency": 0.4}, "power_out")
    assert report.output == pytest.approx(40.0)
    assert report.values["heat"] == pytest.approx(60.0)
    assert {item.name: item.status for item in report.checks} == {
        "efficiency": "satisfied",
        "losses": "satisfied",
    }
    assert all(not item.independent for item in report.checks)


def test_independent_observation_detects_mismatch() -> None:
    report = audit_equations(
        MODEL,
        {"power_in": 100.0, "efficiency": 0.4},
        "power_out",
        observations={"heat": 55.0},
    )
    assert report.values["heat"] == pytest.approx(55.0)
    by_name = {item.name: item for item in report.checks}
    assert by_name["losses"].status == "violated"
    assert by_name["losses"].residual == pytest.approx(-5.0)


def test_fully_observed_equation_is_independent() -> None:
    report = audit_equations(
        MODEL,
        {"power_in": 100.0, "efficiency": 0.4, "power_out": 40.0},
        "power_out",
        observations={"heat": 55.0},
    )
    checks = {item.name: item for item in report.checks}
    assert checks["efficiency"].independent
    assert checks["losses"].independent
    assert checks["losses"].status == "violated"


def test_unavailable_terms_are_reported() -> None:
    @system
    class Demo(metaclass=Interface):
        a: float = field()
        b: float = field()
        c: float = field()

    @equation
    def link(a: float, b: float) -> bool:
        return b == 2 * a

    @equation
    def unattainable(c: float, unknown: float) -> bool:
        return c == unknown + 1

    model = Implementation(Demo, [link, unattainable])
    report = audit_equations(model, {"a": 3.0}, "b")
    assert report.output == pytest.approx(6)
    assert next(item for item in report.checks if item.name == "unattainable").status == "unavailable"


def test_scalar_quantity_audit() -> None:
    @system
    class Demo(metaclass=Interface):
        source: Power = field()
        result: Power = field()

    @equation
    def balance(source: Power, result: Power) -> bool:
        return result == 2 * source

    model = Implementation(Demo, [balance])
    report = audit_equations(model, {"source": 1.0 * kilowatt}, "result", observations={"result": 1900.0 * watt})
    assert report.output == 2000.0 * watt
    check = report.checks[0]
    assert check.status == "violated"
    assert check.independent
    assert check.residual == pytest.approx(-100.0)


def test_mixed_unit_addition_and_quantity_literal() -> None:
    @system
    class Demo(metaclass=Interface):
        source: Power = field()
        heat: Power = field()
        result: Power = field()

    @equation
    def balance(source: Power, heat: Power, result: Power) -> bool:
        return result == source + heat + 100.0 * watt

    model = Implementation(Demo, [balance])
    report = audit_equations(
        model, {"source": 1.0 * kilowatt, "heat": 200.0 * watt}, "result", observations={"result": 1.2 * kilowatt}
    )
    assert report.output == 1300.0 * watt
    assert report.checks[0].status == "violated"
    assert report.checks[0].residual == pytest.approx(-100.0)


def test_unavailable_target_does_not_hide_other_checks() -> None:
    @equation
    def unattainable(a: float, b: float) -> bool:
        return a == b + 1

    model = Implementation(Converter, [efficiency, unattainable, losses])
    report = audit_equations(model, {"power_in": 100.0, "efficiency": 0.4}, "power_out")
    checks = {item.name: item.status for item in report.checks}
    assert checks == {"efficiency": "satisfied", "unattainable": "unavailable", "losses": "satisfied"}
    assert report.values["heat"] == pytest.approx(60.0)
