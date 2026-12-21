"""End-to-end coupled linear planning for three and four unknowns."""

import dataclasses
from typing import TYPE_CHECKING

import pytest
from benchmark_trials import benchmark_trials
from coupled_group_planning import CoupledGroupTrial
from dependency_planning_reference import reference_dependency_plan
from pytest_benchmark.fixture import BenchmarkFixture  # noqa: TC002 - runtime annotation inspection

from bilt.core._structural_analysis._causalization_block_solver._dependency_planning import dependency_blocks

if TYPE_CHECKING:
    from collections.abc import Callable


@pytest.mark.parametrize("size", (3, 4))
def test_coupled_group_planning(benchmark: BenchmarkFixture, request: pytest.FixtureRequest, size: int) -> None:
    """Time fresh linear planning and verify the computed x after each round."""
    benchmark.group = "coupled-groups"
    benchmark.extra_info["timing_scope"] = "cold structural analysis and realisation"
    benchmark_trials(
        benchmark, lambda: CoupledGroupTrial.prepare(size), rounds=request.config.getoption("search_rounds")
    )


@dataclasses.dataclass
class _DependencyTrial:
    operation: Callable[[], object]
    expected: object
    result: object = None
    checked: bool = False

    def analyse(self) -> None:
        self.result = self.operation()

    def check(self) -> dict[str, object]:
        assert self.result == self.expected
        self.checked = True
        return {}

    def close(self) -> None:
        self.result = None


@pytest.mark.parametrize(
    ("size", "layout"), ((1, "chain"), (16, "chain"), (128, "chain"), (128, "coupled"), (128, "sparse"))
)
@pytest.mark.parametrize("reference", (True, False), ids=("reference", "native"))
def test_native_dependency_planning(
    benchmark: BenchmarkFixture, request: pytest.FixtureRequest, size: int, layout: str, *, reference: bool
) -> None:
    """Compare closure, graph assembly, SCC ordering and transfer end to end."""

    def prepare() -> _DependencyTrial:
        names = tuple(f"v{index:04d}" for index in range(size))
        rows: dict[str, tuple[str, ...]] = {
            name: (names[index - 1] if index else "input",) for index, name in enumerate(names)
        }
        if layout == "coupled":
            for index in range(0, size, 2):
                rows[names[index]] += (names[index + 1],)
        targets = (names[0] if layout == "sparse" else names[-1],)
        available = {"input"}
        steps = dict(zip(names, names, strict=True))
        expected = reference_dependency_plan(rows, available, targets)

        def operation() -> object:
            if reference:
                return reference_dependency_plan(rows, available, targets)
            return dependency_blocks(steps, available, targets, rows.__getitem__)

        return _DependencyTrial(operation, expected)

    benchmark.group = "settled-dependency-planning"
    benchmark.extra_info.update(
        timing_scope="complete dependency closure, SCC grouping and ordering from settled rows",
        strategy="reference" if reference else "native",
        size=size,
        layout=layout,
    )
    benchmark_trials(benchmark, prepare, rounds=request.config.getoption("search_rounds"))
