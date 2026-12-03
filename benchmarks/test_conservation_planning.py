"""Controlled conservation comparisons with independently checked scalar values."""

import json
import statistics
import sys
import time
import typing

import pytest
from conservation_models import conservation_cases

from bilt._backend._python import PYTHON_BACKEND
from bilt.experimental import audit_plan_conservation, compare_conservation_plans
from bilt.experimental._evaluation import lower_scalar_values

if typing.TYPE_CHECKING:
    from conservation_models import ConservationCase

    from bilt import Implementation
    from bilt.experimental import ConservationAuditReport, ConservationPlanTrial, PolynomialAssessment


def _check_values(case: ConservationCase, model: Implementation, values: dict[str, object]) -> None:
    assert case.output in values
    assert values.keys() <= case.reference.keys()
    expected = lower_scalar_values(model, "independent reference", {name: case.reference[name] for name in values})
    actual = lower_scalar_values(model, "computed values", values)
    assert actual == pytest.approx(expected, rel=1e-9, abs=1e-12)


def _coverage(checks: tuple[PolynomialAssessment, ...]) -> dict[str, int | float | None]:
    errors = [check.relative_error for check in checks if check.relative_error is not None]
    return {
        "selected": len(checks),
        "satisfied": sum(check.status == "satisfied" for check in checks),
        "violated": sum(check.status == "violated" for check in checks),
        "unavailable": sum(check.status == "unavailable" for check in checks),
        "max_relative_error": max(errors, default=None),
    }


def _trial(trial: ConservationPlanTrial) -> dict[str, object]:
    return {
        "computed_ports": trial.computed_ports,
        "cyclic_blocks": trial.cyclic_blocks,
        "largest_cyclic_block": max(
            (len(block.steps) for block in trial.inspection.plan.blocks if block.is_cyclic), default=0
        ),
        "planning_seconds": trial.planning_seconds,
        "chaining_seconds": trial.chaining_seconds,
        "warm_exposed_seconds": trial.warm_seconds,
        "established": trial.established,
        "coverage": _coverage(trial.assessments),
        "equation_proof_count": sum(check.proof != "not_established" for check in trial.inspection.checks),
    }


def _minimal_api(case: ConservationCase, repeats: int) -> dict[str, object]:
    model = case.build()
    inputs = case.inputs
    start = time.perf_counter()
    value = model.evaluate(inputs, case.output, PYTHON_BACKEND)
    cold = time.perf_counter() - start
    _check_values(case, model, inputs | {case.output: value})
    warm: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        value = model.evaluate(inputs, case.output, PYTHON_BACKEND)
        warm.append(time.perf_counter() - start)
        _check_values(case, model, inputs | {case.output: value})
    return {"cold_api_seconds": cold, "warm_api_seconds": statistics.median(warm)}


def _check_audit(case: ConservationCase, model: Implementation, report: ConservationAuditReport) -> None:
    _check_values(case, model, case.inputs | report.original_values | report.additional_values)
    _check_values(case, model, {case.output: report.result})
    assert not report.unavailable
    assert report.checks
    assert all(check.assessment.status == "satisfied" for check in report.checks)


def _audit_api(case: ConservationCase, repeats: int) -> dict[str, object]:
    model = case.build()
    inputs = case.inputs
    start = time.perf_counter()
    report = audit_plan_conservation(model, inputs, case.output)
    cold = time.perf_counter() - start
    _check_audit(case, model, report)
    warm: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        repeated = audit_plan_conservation(model, inputs, case.output)
        warm.append(time.perf_counter() - start)
        _check_audit(case, model, repeated)
    return {
        "cold_api_seconds": cold,
        "warm_api_seconds": statistics.median(warm),
        "cold_original_seconds": report.original_seconds,
        "cold_extension_seconds": report.extension_seconds,
        "computed_ports": len(report.original_values.keys() | report.additional_values.keys()),
        "additional_ports": len(report.additional_values),
        "coverage": _coverage(tuple(check.assessment for check in report.checks)),
    }


def _comparison(case: ConservationCase, repeats: int) -> dict[str, object]:
    model = case.build()
    report = compare_conservation_plans(model, case.inputs, case.output, repeats=repeats)
    for trial in (report.minimal, report.expanded, report.scored):
        _check_values(case, model, trial.values)
        assert not any(check.status == "violated" for check in trial.assessments)
    for trial in (report.expanded, report.scored):
        assert trial.assessments
        assert all(check.status == "satisfied" for check in trial.assessments)
    assert report.scored.established
    _check_values(case, model, {case.output: report.require_result()})
    return {
        "minimal_route": _trial(report.minimal),
        "expanded_route": _trial(report.expanded),
        "scored_route": _trial(report.scored),
        "scored_candidates": report.scored_candidates,
        "discovery_seconds": report.discovery_seconds,
        "derived_routes": len(report.derived_routes),
        "expanded_targets": report.expanded_targets,
    }


@pytest.mark.parametrize("case", conservation_cases(), ids=lambda case: case.name)
def test_conservation_planning_benchmark(case: ConservationCase, request: pytest.FixtureRequest) -> None:
    """Emit one checked JSON observation per fresh round, without speed thresholds."""
    rounds: int = request.config.getoption("search_rounds")
    for round_number in range(rounds):
        # Rotate strategy groups to reduce systematic first/last timing bias.
        strategies = (_minimal_api, _audit_api, _comparison)
        offset = round_number % len(strategies)
        row: dict[str, object] = {"case": case.name, "round": round_number, "warm_repeats": 5}
        for strategy in strategies[offset:] + strategies[:offset]:
            row[strategy.__name__.removeprefix("_")] = strategy(case, 5)
        sys.stdout.write("CONSERVATION_BENCHMARK " + json.dumps(row, sort_keys=True) + "\n")
