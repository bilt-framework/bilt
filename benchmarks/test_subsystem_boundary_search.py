"""Bounded cold search for a scalar outlet across a subsystem boundary."""

import math

import pytest
from benchmark_trials import benchmark_trials
from bounded_search import BoundedSearchTrial
from pytest_benchmark.fixture import BenchmarkFixture  # noqa: TC002 - runtime annotation inspection
from structural_search import SearchWorkBudgetError, instrument
from subsystem_boundary_models import EXPECTED_OUTLET, RAW_INPUTS, Process, build_subsystem_boundary_model

MATCHING_BUDGET = 2_000
RESOLUTION_BUDGET = 20_000


def _prepare_trial(*, nested: bool) -> BoundedSearchTrial[float]:
    def verify(value: float) -> dict[str, object]:
        assert math.isclose(value, EXPECTED_OUTLET, rel_tol=1e-10), value
        return {
            "outlet": value,
            "formulation": "nested" if nested else "flat",
            "expected_outlet": EXPECTED_OUTLET,
        }

    return BoundedSearchTrial(
        implementation=build_subsystem_boundary_model(nested=nested),
        evaluate=lambda: Process(**RAW_INPUTS).outlet,
        verify=verify,
        matching_budget=MATCHING_BUDGET,
        resolution_budget=RESOLUTION_BUDGET,
    )


@pytest.mark.parametrize("nested", (False, True), ids=("flat", "nested"))
def test_subsystem_boundary_search(
    benchmark: BenchmarkFixture, request: pytest.FixtureRequest, *, nested: bool
) -> None:
    """Compare the nested search with the flattened balances."""
    benchmark.group = "subsystem-boundary-scc"
    benchmark.extra_info["timing_scope"] = "cold outlet evaluation including structural work counters"
    benchmark_trials(
        benchmark,
        lambda: _prepare_trial(nested=nested),
        rounds=request.config.getoption("search_rounds"),
    )


@pytest.mark.parametrize(
    ("counter", "matching_budget", "resolution_budget"),
    (("execution_matching_calls", 0, None), ("dependency_resolution_entries", None, 0)),
    ids=("matching", "resolution"),
)
def test_subsystem_boundary_work_limits(
    counter: str, matching_budget: int | None, resolution_budget: int | None
) -> None:
    """Each limit stops the next operation without counting it as completed."""
    implementation = build_subsystem_boundary_model(nested=False)
    resources, counts = instrument("scc", matching_budget=matching_budget, resolution_budget=resolution_budget)
    with resources, implementation, pytest.raises(SearchWorkBudgetError, match=f"^{counter}$"):
        _ = Process(**RAW_INPUTS).outlet
    assert counts[counter] == 0
