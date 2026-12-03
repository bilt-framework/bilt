"""Candidate discovery on independent, reproducible operating-point designs."""

from fractions import Fraction
from itertools import product
from typing import Annotated

import pytest

from bilt import Implementation, Interface, Quantity, equation, field, system
from bilt._backend._python import PYTHON_BACKEND
from bilt.experimental import (
    audit_plan_conservation,
    compare_conservation_plans,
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


def test_audit_extends_only_missing_balance_quantities() -> None:
    model = Implementation(Converter, [electric, thermal])
    inputs: dict[str, object] = {"power_in": 100.0 * watt, "efficiency": 0.8 * fraction}
    report = audit_plan_conservation(model, inputs, "power_out")
    assert report.result == model.evaluate(inputs, "power_out", PYTHON_BACKEND)
    assert report.original_values.keys() == {"power_out"}
    assert report.audit_targets == ("heat",)
    assert report.additional_values.keys() == {"heat"}
    assert len(report.checks) == 1
    check = report.checks[0]
    assert check.original_missing_ports == frozenset({"heat"})
    assert check.assessment.status == "satisfied"
    assert check.assessment.relative_error == pytest.approx(0.0, abs=1e-12)
    assert check.assessment.sources == {"power_in": "input", "power_out": "computed", "heat": "computed"}


def test_audit_does_not_solve_when_all_balance_values_are_supplied() -> None:
    model = Implementation(Converter, [electric, thermal])
    inputs = {"power_in": 100.0 * watt, "power_out": 80.0 * watt, "heat": 15.0 * watt}
    report = audit_plan_conservation(model, inputs, "power_out")
    assert report.result == inputs["power_out"]
    assert report.audit_targets == ()
    assert not report.additional_values
    check = report.checks[0]
    assert check.assessment.status == "violated"
    assert set(check.assessment.sources.values()) == {"input"}


def test_audit_keeps_observations_out_of_the_solver() -> None:
    model = Implementation(Converter, [electric, thermal])
    inputs: dict[str, object] = {"power_in": 100.0 * watt, "efficiency": 0.8 * fraction}
    report = audit_plan_conservation(model, inputs, "power_out", observations={"heat": 15.0 * watt})
    assert report.result == model.evaluate(inputs, "power_out", PYTHON_BACKEND)
    assert report.audit_targets == ()
    assert not report.additional_values
    assert report.checks[0].assessment.status == "violated"
    assert report.checks[0].assessment.sources["heat"] == "observation"


def test_reverse_audit_preserves_requested_efficiency_dependent_power() -> None:
    model = Implementation(Converter, [electric, thermal])
    inputs: dict[str, object] = {"power_out": 80.0 * watt, "efficiency": 0.8 * fraction}
    report = audit_plan_conservation(model, inputs, "power_in")
    assert report.result == model.evaluate(inputs, "power_in", PYTHON_BACKEND)
    assert report.audit_targets == ("heat",)
    assert report.checks[0].assessment.status == "satisfied"


def test_constrained_planning_expands_targets_and_preserves_output() -> None:
    model = Implementation(Converter, [electric, thermal])
    inputs: dict[str, object] = {"power_in": 100.0 * watt, "efficiency": 0.8 * fraction}
    report = compare_conservation_plans(model, inputs, "power_out")
    assert report.expanded_targets == ("power_out", "heat")
    assert report.minimal.computed_ports == 1
    assert report.expanded.computed_ports == report.scored.computed_ports == len(report.expanded_targets)
    assert report.scored.established
    assert report.require_result() == model.evaluate(inputs, "power_out", PYTHON_BACKEND)
    assert report.scored_candidates >= 1
    assert report.minimal.assessments[0].status == "unavailable"
    assert report.scored.assessments[0].status == "satisfied"


def test_constrained_planning_rejects_supplied_inconsistent_balance() -> None:
    model = Implementation(Converter, [electric, thermal])
    inputs = {"power_in": 100.0 * watt, "power_out": 80.0 * watt, "heat": 15.0 * watt}
    report = compare_conservation_plans(model, inputs, "power_out")
    assert report.scored.computed_ports == 0
    assert report.scored.assessments[0].status == "violated"
    with pytest.raises(ValueError, match="Conservation could not be established"):
        report.require_result()


def test_constrained_planning_exposes_exact_derived_shortcut_without_using_it() -> None:
    model = Implementation(Converter, [electric, thermal])
    inputs: dict[str, object] = {"power_in": 100.0 * watt, "heat": 20.0 * watt}
    report = compare_conservation_plans(model, inputs, "power_out")
    assert report.scored.computed_ports == len({"efficiency", "power_out"})
    assert report.require_result() == model.evaluate(inputs, "power_out", PYTHON_BACKEND)
    assert len(report.derived_routes) == 1
    route = report.derived_routes[0]
    assert route.replaced_equation == "electric"
    assert route.weights == {"electric": Fraction(1), "thermal": Fraction(1)}
    assert route.dependencies == frozenset({"power_in", "heat"})
    assert route.potentially_omitted_ports == frozenset({"efficiency"})


@equation
def balance(power_in: Power, power_out: Power, heat: Power) -> bool:
    return power_in == power_out + heat


@equation
def proportional_loss(power_out: Power, heat: Power, efficiency: Efficiency) -> bool:
    return heat == power_out * efficiency


def test_constrained_planning_examines_alternative_maximum_matchings() -> None:
    model = Implementation(Converter, [balance, proportional_loss])
    inputs: dict[str, object] = {"power_in": 100.0 * watt, "efficiency": 0.25 * fraction}
    report = compare_conservation_plans(model, inputs, "power_out")
    assert report.scored_candidates > 1
    assert report.minimal.computed_ports == report.scored.computed_ports == len(report.expanded_targets)
    assert report.scored.cyclic_blocks == 1
    assert report.scored.established
    assert report.require_result() == model.evaluate(inputs, "power_out", PYTHON_BACKEND)
