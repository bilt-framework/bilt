"""Bounded cold search for a scalar outlet across a subsystem boundary."""

import math
from collections import Counter
from dataclasses import dataclass, field

import pytest
from benchmark_trials import benchmark_trials
from pytest_benchmark.fixture import BenchmarkFixture  # noqa: TC002 - runtime annotation inspection
from structural_search import SearchWorkBudgetError, instrument
from subsystem_boundary_models import EXPECTED_OUTLET, RAW_INPUTS, Process, build_subsystem_boundary_model

from bilt import Implementation  # noqa: TC001 - runtime dataclass annotation

MATCHING_BUDGET = 2_000
RESOLUTION_BUDGET = 20_000


@dataclass
class SubsystemBoundaryTrial:
    """Evaluate one fresh model with a deterministic search budget."""

    nested: bool
    implementation: Implementation
    counts: Counter[str] = field(default_factory=Counter)
    value: float | None = None
    exhausted_counter: str | None = None
    checked: bool = False

    def analyse(self) -> None:
        """Evaluate through the public outlet field and count structural work."""
        resources, self.counts = instrument("scc", matching_budget=MATCHING_BUDGET, resolution_budget=RESOLUTION_BUDGET)
        try:
            with resources, self.implementation:
                self.value = Process(**RAW_INPUTS).outlet
        except SearchWorkBudgetError as error:
            self.exhausted_counter = error.counter

    def check(self) -> dict[str, object]:
        """Verify a calculated outlet or record the nested search limit."""
        result: dict[str, object] = {
            "formulation": "nested" if self.nested else "flat",
            "matching_budget": MATCHING_BUDGET,
            "resolution_budget": RESOLUTION_BUDGET,
            "matching_attempts": self.counts["execution_matching_calls"],
            "resolution_entries": self.counts["dependency_resolution_entries"],
            "planning_rejections": self.counts["planning_rejections"],
            "expected_outlet": EXPECTED_OUTLET,
        }
        if self.exhausted_counter is None:
            assert self.value is not None
            assert math.isclose(self.value, EXPECTED_OUTLET, rel_tol=1e-10), self.value
            result.update(status="solved", outlet=self.value)
        else:
            assert self.nested, "The flat control must solve within the work budget."
            assert self.value is None
            result.update(status="budget_exceeded", exhausted_counter=self.exhausted_counter)
        self.checked = True
        return result

    def close(self) -> None:
        """The analysis context owns all trial resources."""


@pytest.mark.parametrize("nested", (False, True), ids=("flat", "nested"))
def test_subsystem_boundary_search(
    benchmark: BenchmarkFixture, request: pytest.FixtureRequest, *, nested: bool
) -> None:
    """Compare the nested search with the flattened balances."""
    benchmark.group = "subsystem-boundary-scc"
    benchmark.extra_info["timing_scope"] = "cold outlet evaluation including structural work counters"
    benchmark_trials(
        benchmark,
        lambda: SubsystemBoundaryTrial(nested, build_subsystem_boundary_model(nested=nested)),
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
