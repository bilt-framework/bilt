"""Candidate discovery on independent, reproducible operating-point designs."""

from fractions import Fraction
from itertools import product
from typing import Annotated

import pytest

from bilt import Implementation, Interface, Quantity, equation, field, system
from bilt.experimental import (
    discover_linear_invariants,
    discover_verified_invariants,
    inspect_plan_conservation,
    verify_linear_invariant,
)
from bilt.units import fraction, kilowatt, watt
from bilt.units.dimensions import DIMENSIONLESS, POWER

Power = Annotated[Quantity, POWER]
Efficiency = Annotated[Quantity, DIMENSIONLESS]


@system
class Converter(metaclass=Interface):
    power_in: Power = field()
    efficiency: Efficiency = field()
    power_out: Power = field()
    heat: Power = field()


@equation
def electric(power_in: Power, efficiency: Efficiency, power_out: Power) -> bool:
    return power_out == power_in * efficiency


@equation
def thermal(power_in: Power, efficiency: Efficiency, heat: Power) -> bool:
    return heat == power_in * (1.0 * fraction - efficiency)


@equation
def sampled_only(power_in: Power, efficiency: Efficiency, heat: Power) -> bool:
    # This extra term vanishes at all three discovery efficiencies, but not between them.
    perturbation = (efficiency - 0.2 * fraction) * (efficiency - 0.5 * fraction) * (efficiency - 0.8 * fraction)
    return heat == power_in * (1.0 * fraction - efficiency + perturbation)


def _grid(powers: tuple[float, ...], efficiencies: tuple[float, ...]) -> list[dict[str, object]]:
    return [{"power_in": power * watt, "efficiency": eta * fraction} for power, eta in product(powers, efficiencies)]


def _scenarios() -> list[dict[str, object]]:
    # Full factorial: vary power and efficiency independently, including range boundaries.
    return _grid((50.0, 100.0, 150.0), (0.2, 0.5, 0.8))


def _validation() -> list[dict[str, object]]:
    # Interleaved levels test the unchanged coefficients off the fitting grid.
    return _grid((75.0, 125.0), (0.35, 0.65))


def test_discover_energy_balance_without_a_declared_contract() -> None:
    model = Implementation(Converter, [electric, thermal])
    candidates = discover_linear_invariants(model, _scenarios(), validation_scenarios=_validation())
    assert len(candidates) == 1
    candidate = candidates[0]
    coefficients = candidate.coefficients
    assert abs(coefficients["power_in"]) == pytest.approx(1)
    assert coefficients["power_out"] == pytest.approx(-coefficients["power_in"])
    assert coefficients["heat"] == pytest.approx(-coefficients["power_in"])
    assert candidate.maximum_residual == pytest.approx(0, abs=1e-7)
    assert candidate.maximum_validation_residual == pytest.approx(0, abs=1e-7)
    assert candidate.discovery_rank == len(coefficients) - 1
    assert candidate.discovery_points == len(_scenarios())
    assert candidate.validation_points == len(_validation())
    assert candidate.status == "candidate"


def test_no_conservation_claim_from_efficiency_alone() -> None:
    model = Implementation(Converter, [electric])
    assert discover_linear_invariants(model, _scenarios(), validation_scenarios=_validation()) == ()


def test_need_distinct_operating_points() -> None:
    model = Implementation(Converter, [electric, thermal])
    with pytest.raises(ValueError, match="at least three"):
        discover_linear_invariants(model, _scenarios()[:2], validation_scenarios=_validation())
    with pytest.raises(ValueError, match="distinct"):
        discover_linear_invariants(model, _scenarios(), validation_scenarios=_scenarios())


def test_holdout_rejects_relationship_that_only_holds_on_fitting_grid() -> None:
    model = Implementation(Converter, [electric, sampled_only])
    assert discover_linear_invariants(model, _scenarios(), validation_scenarios=_validation()) == ()


def test_fixed_efficiency_does_not_identify_unique_conservation_relationship() -> None:
    model = Implementation(Converter, [electric, thermal])
    fixed = _grid((50.0, 75.0, 100.0, 125.0, 150.0), (0.5,))
    assert discover_linear_invariants(model, fixed, validation_scenarios=_validation()) == ()


def test_unit_conversion_does_not_change_candidate() -> None:
    model = Implementation(Converter, [electric, thermal])
    converted = [
        {"power_in": (power / 1000) * kilowatt, "efficiency": eta * fraction}
        for power, eta in product((50.0, 100.0, 150.0), (0.2, 0.5, 0.8))
    ]
    original = discover_linear_invariants(model, _scenarios(), validation_scenarios=_validation())
    candidates = discover_linear_invariants(model, converted, validation_scenarios=_validation())
    assert len(candidates) == 1
    assert candidates[0].coefficients == pytest.approx(original[0].coefficients)


def test_discovery_returns_exact_equation_certificate() -> None:
    model = Implementation(Converter, [electric, thermal])
    results = discover_verified_invariants(model, _scenarios(), validation_scenarios=_validation())
    assert len(results) == 1
    result = results[0]
    assert result.status == "verified"
    assert result.exact_coefficients == {"heat": Fraction(1), "power_in": Fraction(-1), "power_out": Fraction(1)}
    assert result.equation_weights == {"electric": Fraction(1), "thermal": Fraction(1)}
    assert result.candidate.status == "candidate"


def test_symbolic_verification_rejects_nonidentity_without_resampling() -> None:
    correct = Implementation(Converter, [electric, thermal])
    candidate = discover_linear_invariants(correct, _scenarios(), validation_scenarios=_validation())[0]
    misleading = Implementation(Converter, [electric, sampled_only])
    result = verify_linear_invariant(misleading, candidate)
    assert result.status == "unverified"
    assert result.equation_weights == {}
    assert result.exact_coefficients


def test_minimal_plan_has_partial_conservation_coverage() -> None:
    model = Implementation(Converter, [electric, thermal])
    report = inspect_plan_conservation(model, ("power_in", "efficiency"), ("power_out",))
    assert report.selected_equations == frozenset({"electric"})
    assert len(report.checks) == 1
    check = report.checks[0]
    assert check.coverage == "partial"
    assert check.missing_ports == frozenset({"heat"})
    assert check.missing_source_equations == frozenset({"thermal"})
    assert check.proof == "not_established"


def test_joint_plan_covers_conservation_certificate() -> None:
    model = Implementation(Converter, [electric, thermal])
    report = inspect_plan_conservation(model, ("power_in", "efficiency"), ("power_out", "heat"))
    assert report.selected_equations == frozenset({"electric", "thermal"})
    assert len(report.checks) == 1
    check = report.checks[0]
    assert check.coverage == "complete"
    assert check.proof == "source_certificate_covered"
    assert not check.missing_ports
    assert not check.missing_source_equations


def test_available_values_are_not_evidence_of_a_selected_equation() -> None:
    model = Implementation(Converter, [electric, thermal])
    report = inspect_plan_conservation(model, ("power_in", "power_out", "heat"), ("power_out",))
    assert not report.selected_equations
    assert report.checks[0].coverage == "complete"
    assert report.checks[0].proof == "not_established"
