from functools import partial
from unittest.mock import patch

import pytest
from benchmark_trials import benchmark_trials
from linear_models import LinearCase, LinearTrial, linear_cases
from pytest_benchmark.fixture import BenchmarkFixture  # noqa: TC002 - runtime annotation inspection
from structural_search import instrument

from bilt.core._structural_analysis import _realize_block as realization
from bilt.core._structural_analysis._block_classification import classify_coupled_block


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if "linear_case" in metafunc.fixturenames:
        metafunc.parametrize(
            "linear_case", linear_cases(extended=metafunc.config.getoption("search_large")), ids=lambda c: c.label
        )


def test_coupled_linear_analysis(
    benchmark: BenchmarkFixture, request: pytest.FixtureRequest, linear_case: LinearCase
) -> None:
    benchmark.group = "linear-analysis-" + linear_case.label.replace("-hinted", "").replace("-inferred", "")
    benchmark.extra_info["timing_scope"] = "cold Bilt analyser construction, planning, realisation and chaining"
    benchmark_trials(
        benchmark,
        lambda: LinearTrial.prepare(linear_case, "analysis"),
        rounds=request.config.getoption("search_rounds"),
    )
    if request.config.getoption("search_counters"):
        trial = LinearTrial.prepare(linear_case, "analysis")
        try:
            resources, counts = instrument("scc")
            with resources:
                trial.analyse()
            benchmark.extra_info["instrumented"] = trial.check() | {"counts": dict(counts)}
        finally:
            trial.close()


@pytest.mark.parametrize(
    "case",
    (
        LinearCase("electrical", shared=False, hinted=False, backend_name="python"),
        LinearCase("thermal", shared=False, hinted=False, backend_name="python", depth=2),
        LinearCase("electrical", shared=True, hinted=False, backend_name="python"),
    ),
    ids=lambda case: case.label,
)
@pytest.mark.parametrize("native_dependencies", (False, True), ids=("python", "native"))
def test_native_block_compilation(
    benchmark: BenchmarkFixture, request: pytest.FixtureRequest, case: LinearCase, *, native_dependencies: bool
) -> None:
    """Compare actual cold planning and realisation, including graph import."""
    benchmark.group = "native-block-" + case.label
    benchmark.extra_info.update(
        timing_scope="cold Bilt analyser construction, planning, block classification, realisation and chaining",
        dependency_strategy="native-import" if native_dependencies else "python",
    )

    def prepare() -> LinearTrial:
        trial = LinearTrial.prepare(case, "analysis")
        trial.resources.enter_context(
            patch.object(
                realization,
                "classify_coupled_block",
                partial(classify_coupled_block, native_dependencies=native_dependencies),
            )
        )
        return trial

    # Both modes use the same production classifier and independent physical
    # checks, including compilation, output domains, units and numeric values.
    benchmark_trials(benchmark, prepare, rounds=request.config.getoption("search_rounds"))
