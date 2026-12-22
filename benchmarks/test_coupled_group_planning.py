"""End-to-end coupled planning and isolated structural compiler boundaries."""

import dataclasses
from typing import TYPE_CHECKING

import pytest
import rustworkx as rx
from benchmark_trials import benchmark_trials
from candidate_matching_reference import reference_matching, reference_matching_graph
from coupled_group_planning import CoupledGroupTrial
from dependency_planning_reference import reference_dependency_plan
from dm_reference import reference_partition
from incidence_scope_reference import ReferenceIncidence, Row
from producer_hints_reference import reference_producer_hints
from pytest_benchmark.fixture import BenchmarkFixture  # noqa: TC002 - runtime annotation inspection

from bilt._native import NativeIncidence, NativeProducerHints, coupled_components
from bilt.core._structural_analysis._causalization_block_solver._dependency_planning import dependency_blocks
from bilt.core._structural_analysis._causalization_block_solver._dm import DMPartition, partition_ids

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
class _StructuralTrial:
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

    def prepare() -> _StructuralTrial:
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

        return _StructuralTrial(operation, expected)

    benchmark.group = "settled-dependency-planning"
    benchmark.extra_info.update(
        timing_scope="complete dependency closure, SCC grouping and ordering from settled rows",
        strategy="reference" if reference else "native",
        size=size,
        layout=layout,
    )
    benchmark_trials(benchmark, prepare, rounds=request.config.getoption("search_rounds"))


@pytest.mark.parametrize(("size", "queries"), ((16, 1), (128, 1), (128, 16), (1024, 16)))
@pytest.mark.parametrize("reference", (True, False), ids=("reference", "native"))
def test_native_incidence_scope(
    benchmark: BenchmarkFixture, request: pytest.FixtureRequest, size: int, queries: int, *, reference: bool
) -> None:
    """Time a single topology import and distinct request-scoped structural walks."""

    def prepare() -> _StructuralTrial:
        attributes = list(range(size + 1))
        child_interval = 16
        rows: list[Row] = [
            (
                size + 1 + index,
                [index, index + 1],
                index + 1 if index % 4 == 0 else None,
                (index + 1) % child_interval == 0,
            )
            for index in range(size)
        ]
        node_count = len(attributes) + len(rows)
        requests = [([max(0, size - index * 2 - 17)], [size - index * 2]) for index in range(queries)]
        oracle = ReferenceIncidence(node_count, attributes, rows)
        expected = [oracle.scope(supplied, targets) for supplied, targets in requests]

        def operation() -> object:
            topology = (
                ReferenceIncidence(node_count, attributes, rows)
                if reference
                else NativeIncidence(node_count, attributes, rows)
            )
            return [topology.scope(supplied, targets) for supplied, targets in requests]

        return _StructuralTrial(operation, expected)

    benchmark.group = "incidence-scope"
    benchmark.extra_info.update(
        timing_scope="topology import and request scope queries, including result translation",
        strategy="reference" if reference else "native",
        size=size,
        queries=queries,
    )
    benchmark_trials(benchmark, prepare, rounds=request.config.getoption("search_rounds"))


@pytest.mark.parametrize(("size", "layout"), ((1, "chain"), (16, "chain"), (128, "chain"), (1024, "rectangular")))
@pytest.mark.parametrize("reference", (True, False), ids=("reference", "native"))
def test_native_dm_decomposition(
    benchmark: BenchmarkFixture, request: pytest.FixtureRequest, size: int, layout: str, *, reference: bool
) -> None:
    """Compare graph construction, maximum matching and structural regions from indexed tables."""

    def prepare() -> _StructuralTrial:
        attributes = list(range(size))
        nodes = list(range(2 * size))
        edges = [(size + index, index) for index in range(size)]
        edges.extend((size + index, index + 1) for index in range(size - 1))
        if layout == "rectangular":
            # Deliberately isolate one unknown and add a competing row.
            edges = [(row, attr) for row, attr in edges if attr != 0]
            nodes.append(2 * size)
            edges.append((2 * size, size - 1))

        def previous() -> DMPartition:
            graph = rx.PyGraph(multigraph=False)
            graph.add_nodes_from(nodes)
            graph.add_edges_from_no_data(edges)
            return DMPartition(*reference_partition(graph, set(attributes)))

        expected = previous()

        def operation() -> object:
            if reference:
                return previous()
            return partition_ids(nodes, attributes, edges, [])

        return _StructuralTrial(operation, expected)

    benchmark.group = "structural-decomposition"
    benchmark.extra_info.update(
        timing_scope="indexed incidence import, maximum-cardinality matching and decomposition",
        strategy="reference" if reference else "native",
        size=size,
        layout=layout,
    )
    benchmark_trials(benchmark, prepare, rounds=request.config.getoption("search_rounds"))


@pytest.mark.parametrize(("size", "retries"), ((4, 1), (32, 1), (128, 4)))
@pytest.mark.parametrize("reference", (True, False), ids=("reference", "native"))
def test_native_candidate_matching(
    benchmark: BenchmarkFixture, request: pytest.FixtureRequest, size: int, retries: int, *, reference: bool
) -> None:
    """Measure weighted candidate construction and repeated edge-removal matching."""

    def prepare() -> _StructuralTrial:
        attributes = list(range(size + 1))
        rows: list[Row] = [
            (
                size + 1 + index,
                [index, index + 1],
                index + 1 if index % 4 == 0 else None,
                (index + 1) % 4 == 0,
            )
            for index in range(size)
        ]
        node_count = len(attributes) + len(rows)
        supplied = [0]

        def previous() -> object:
            graph = reference_matching_graph(node_count, rows, supplied, [])
            results = []
            for _ in range(retries):
                matched = reference_matching(graph)
                results.append(matched)
                if matched:
                    graph.remove_edge(*min(matched))
            return results

        expected = previous()

        def operation() -> object:
            if reference:
                return previous()
            topology = NativeIncidence(node_count, attributes, rows)
            graph = topology.matching_graph(supplied, [])
            results = []
            for _ in range(retries):
                matched = {(min(a, b), max(a, b)) for a, b in graph.matching()}
                results.append(matched)
                if matched:
                    graph.remove_edges([min(matched)])
            return results

        return _StructuralTrial(operation, expected)

    benchmark.group = "candidate-matching"
    benchmark.extra_info.update(
        timing_scope="incidence import, weighted candidate construction and matching retries",
        strategy="reference" if reference else "native",
        size=size,
        retries=retries,
    )
    benchmark_trials(benchmark, prepare, rounds=request.config.getoption("search_rounds"))


def _reference_coupling(rows: list[tuple[list[int], int | None]], target: int) -> frozenset[frozenset[int]]:
    size = len(rows)
    graph = rx.PyGraph(multigraph=False)
    graph.add_nodes_from(range(2 * size))
    for index, (dependencies, direction) in enumerate(rows):
        for attribute in dependencies if direction is None else [direction]:
            graph.add_edge(size + index, attribute, None)
    matching = rx.max_weight_matching(graph, max_cardinality=True)
    if len(matching) != size:
        return frozenset()
    dependencies_graph = rx.PyDiGraph(multigraph=False)
    dependencies_graph.add_nodes_from(range(size))
    for first, second in matching:
        output, row = min(first, second), max(first, second) - size
        for consumed in rows[row][0]:
            if consumed != output:
                dependencies_graph.add_edge(consumed, output, None)
    required = rx.ancestors(dependencies_graph, target) | {target}
    return frozenset(
        frozenset(component)
        for component in rx.strongly_connected_components(dependencies_graph)
        if len(component) > 1 and required.intersection(component)
    )


@pytest.mark.parametrize("size", (4, 32, 128))
@pytest.mark.parametrize("reference", (True, False), ids=("reference", "native"))
def test_native_coupling_proof(
    benchmark: BenchmarkFixture, request: pytest.FixtureRequest, size: int, *, reference: bool
) -> None:
    """Measure the indexed perfect-matching and target-coupling proof together."""

    def prepare() -> _StructuralTrial:
        rows: list[tuple[list[int], int | None]] = [
            (sorted({index, index ^ 1, *([index - 1] if index else [])}), None) for index in range(size)
        ]
        target = size - 1

        def operation() -> object:
            if reference:
                return _reference_coupling(rows, target)
            return frozenset(
                frozenset(attribute for attribute, _ in component) for component in coupled_components(rows, target)
            )

        return _StructuralTrial(operation, _reference_coupling(rows, target))

    benchmark.group = "coupling-proof"
    benchmark.extra_info.update(
        timing_scope="indexed perfect matching and target-relevant coupled components",
        strategy="reference" if reference else "native",
        size=size,
    )
    benchmark_trials(benchmark, prepare, rounds=request.config.getoption("search_rounds"))


@pytest.mark.parametrize(("size", "layout"), ((4, "square"), (32, "square"), (128, "rectangular")))
@pytest.mark.parametrize("reference", (True, False), ids=("reference", "native"))
def test_native_producer_hints(
    benchmark: BenchmarkFixture, request: pytest.FixtureRequest, size: int, layout: str, *, reference: bool
) -> None:
    """Measure graph import and lazy closed-candidate discovery."""

    def prepare() -> _StructuralTrial:
        rows = [sorted({index, index ^ 1}) for index in range(size)]
        attribute_count = size
        if layout == "rectangular":
            attribute_count += 1
            rows[-1].append(size)

        def operation() -> object:
            if reference:
                return frozenset(tuple(candidate) for candidate in reference_producer_hints(attribute_count, rows))
            hints = NativeProducerHints(attribute_count, rows)
            return frozenset(tuple(candidate) for candidate in iter(hints.next_candidate, None))

        expected = frozenset(tuple(candidate) for candidate in reference_producer_hints(attribute_count, rows))
        return _StructuralTrial(operation, expected)

    benchmark.group = "producer-hints"
    benchmark.extra_info.update(
        timing_scope="partial matching and closed coupled candidate discovery",
        strategy="reference" if reference else "native",
        size=size,
        layout=layout,
    )
    benchmark_trials(benchmark, prepare, rounds=request.config.getoption("search_rounds"))
