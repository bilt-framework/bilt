"""Regression benchmark for dependency settlement in a coupled subsystem graph."""

import pytest
from benchmark_trials import benchmark_trials
from pytest_benchmark.fixture import BenchmarkFixture  # noqa: TC002 - runtime annotation inspection
from recycle_settlement import RecycleSettlementTrial


@pytest.mark.parametrize(
    ("embedded", "output"),
    (
        (False, "reactor_co2"),
        (True, "reactor_co2"),
        (True, "rwgs_extent"),
        (True, "changes"),
        (True, "outlet"),
        (True, "product"),
    ),
    ids=("isolated-carbon", "embedded-carbon", "extent", "changes", "outlet", "product"),
)
def test_recycle_settlement(
    benchmark: BenchmarkFixture, request: pytest.FixtureRequest, *, embedded: bool, output: str
) -> None:
    """Compare identical carbon equations in isolation and in the full process."""
    benchmark.group = "recycle-settlement"
    benchmark.extra_info["timing_scope"] = "cold field evaluation including structural work counters"
    benchmark_trials(
        benchmark,
        lambda: RecycleSettlementTrial.prepare(embedded=embedded, output=output),
        rounds=request.config.getoption("search_rounds"),
    )
