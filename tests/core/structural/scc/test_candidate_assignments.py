import itertools
import typing

import pytest

from bilt import equation, transform
from bilt._backend._python._backend import PYTHON_BACKEND
from bilt.core._evaluation_context import EvaluationContext
from bilt.core._evaluation_request import EvaluationRequest
from bilt.core._structural_analysis._causalization_block_solver import _backend as solver
from bilt.core._structural_analysis._causalization_block_solver import _search as search
from bilt.core._structural_analysis._causalization_block_solver._matching import MatchingGraph, Payload
from bilt.core._structural_analysis._plan import PlanStep
from bilt.core._structural_analysis._realize import RealizationFailure
from bilt.symbolic._domains import Domain

if typing.TYPE_CHECKING:
    from bilt.core._model_constituent import BiltModelConstituent


@transform
def x(a: float) -> float:
    return a + 1


@transform
def y(a: float) -> float:
    return a * 2


def _graph(*, extra: bool = False, unused: int = 0) -> MatchingGraph:
    payloads: list[Payload] = ["x", x, "y", y]
    edges = [(0, 1, 1), (2, 3, 1)]
    if extra:
        payloads.append("missing")
    for index in range(unused):
        node = len(payloads)
        payloads.extend((f"unused_{index}", y))
        edges.append((node, node + 1, 0))
    return MatchingGraph.from_table(payloads, edges)


def _unexpected_matching(_: MatchingGraph) -> dict[str, BiltModelConstituent]:
    message = "A producerless target must be pruned before matching."
    raise AssertionError(message)


@pytest.mark.parametrize("present", (False, True))
def test_missing_or_isolated_target_skips_matching(monkeypatch: pytest.MonkeyPatch, *, present: bool) -> None:
    graph = _graph(extra=present)
    monkeypatch.setattr(search, "find_matching", _unexpected_matching)
    assert list(search.candidate_assignments(graph, {}, output="missing")) == []


@pytest.mark.parametrize("preexisting", (False, True))
def test_failed_target_producer_prunes_retries(monkeypatch: pytest.MonkeyPatch, *, preexisting: bool) -> None:
    graph = _graph()
    step = PlanStep(operation=x, output="x")
    failure = RealizationFailure(failed_plan_step=step)
    failures = {step: failure} if preexisting else {}
    candidates = search.candidate_assignments(graph, failures, output="x")
    if not preexisting:
        assert next(candidates)["x"] is x
        failures[step] = failure
    monkeypatch.setattr(search, "find_matching", _unexpected_matching)
    assert list(candidates) == []


def test_prunes_targetless_descendants_and_preserves_other_choices(monkeypatch: pytest.MonkeyPatch) -> None:
    graph = _graph()
    original_edges = graph.edge_list()
    matching = search.find_matching
    calls = []

    def checked_matching(candidate: MatchingGraph) -> dict[str, BiltModelConstituent]:
        node = next(node for node in candidate.node_indices() if candidate[node] == "x")
        assert candidate.degree(node) > 0
        calls.append(candidate)
        return matching(candidate)

    monkeypatch.setattr(search, "find_matching", checked_matching)
    assignments = list(search.candidate_assignments(graph, {}, output="x"))
    assert {frozenset(assignment) for assignment in assignments} == {frozenset({"x", "y"})}
    expected_calls = 1
    assert len(calls) == expected_calls
    assert graph.edge_list() == original_edges


def test_matching_omitting_target_still_explores_alternatives() -> None:
    @equation
    def relation(x: float, y: float) -> bool:
        return x == y + 1

    graph = MatchingGraph.from_table(["x", "y", relation], [(0, 2, 0), (1, 2, 1)])
    assert search.find_matching(graph) == {"y": relation}
    assignments = list(search.candidate_assignments(graph, {}, output="x"))
    assert any(assignment.get("x") is relation for assignment in assignments)


def test_supplied_target_needs_no_producer() -> None:
    analyser = solver.CausalizationStructuralAnalyzer([y], PYTHON_BACKEND)
    assert analyser.required_inputs_for_target({"x"}, "x") == frozenset({"x"})
    with EvaluationContext():
        case = analyser.analyse(EvaluationRequest(output="x", input_domains={"x": Domain.scalar()}))
        expected = 4.0
        assert PYTHON_BACKEND.chain_case(case).callable(x=expected) == expected


def test_unrelated_matching_edges_do_not_spawn_target_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    graph = _graph(unused=12)

    original = search.find_matching
    calls = []

    def counted_matching(candidate: MatchingGraph) -> dict[str, BiltModelConstituent]:
        calls.append(candidate)
        return original(candidate)

    monkeypatch.setattr(search, "find_matching", counted_matching)
    candidates = list(search.candidate_assignments(graph, {}, output="x"))
    assert len(candidates) == 1
    assert candidates[0]["x"] is x
    assert len(calls) == 1


def test_target_dependency_producer_alternatives_still_get_searched() -> None:
    @equation
    def target(x: float, y: float) -> bool:
        return x == y + 1

    @equation
    def source(y: float, z: float) -> bool:
        return y == z + 2

    graph = MatchingGraph.from_table(["x", "y", "z", target, source], [(0, 3, 1), (1, 3, 0), (1, 4, 1), (2, 4, 0)])

    assignments = list(search.candidate_assignments(graph, {}, output="x"))
    assert assignments[0]["x"] is target
    assert assignments[0]["y"] is source
    assert any(candidate.get("x") is target and "y" not in candidate for candidate in assignments)


class _SmallEquation:
    def __init__(self, name: str, parameters: tuple[str, ...]) -> None:
        self.__bilt_name__ = name
        self.__bilt_parameters__ = parameters


def _exhaustive_candidates(graph: MatchingGraph, *, target: str) -> list[dict[str, BiltModelConstituent]]:
    """Reference search that tries every matched edge, including unrelated ones."""
    target_node = next(node for node in graph.node_indices() if graph[node] == target)
    pending = [graph]
    visited: set[frozenset[tuple[int, int]]] = set()
    found = []
    while pending:
        candidate = pending.pop()
        if candidate.degree(target_node) == 0:
            continue
        edges = list(candidate.edge_list())
        signature = frozenset((min(a, b), max(a, b)) for a, b in edges)
        if signature in visited:
            continue
        visited.add(signature)
        assignments = search.find_matching(candidate)
        found.append(assignments)
        for first, second in edges:
            name, operation = (
                (candidate[first], candidate[second])
                if isinstance(candidate[first], str)
                else (candidate[second], candidate[first])
            )
            if isinstance(name, str) and assignments.get(name) is operation:
                alternative = candidate.copy()
                alternative.remove_edge(first, second)
                pending.append(alternative)
    return found


def _target_route(assignments: dict[str, BiltModelConstituent], target: str) -> tuple[tuple[str, str | None], ...]:
    route: dict[str, str | None] = {}
    pending = [target]
    while pending:
        attribute = pending.pop()
        if attribute in route:
            continue
        operation = assignments.get(attribute)
        route[attribute] = None if operation is None else operation.__bilt_name__
        if operation is not None:
            pending.extend(parameter for parameter in operation.__bilt_parameters__ if parameter != attribute)
    return tuple(sorted(route.items()))


def test_exhaustive_small_matching_routes_match_unpruned_search() -> None:
    """Retain target routes across all small incidence patterns, including cycles."""
    names = ("x", "y", "z")
    port_sets = [ports for size in range(1, len(names) + 1) for ports in itertools.combinations(names, size)]
    for relations in itertools.product(port_sets, repeat=3):
        if not any("x" in ports for ports in relations):
            continue
        attributes = {name: index for index, name in enumerate(names)}
        payloads: list[Payload] = list(names)
        edges = []
        for index, ports in enumerate(relations):
            operation = len(payloads)
            payloads.append(typing.cast("BiltModelConstituent", _SmallEquation(f"relation_{index}", ports)))
            edges.extend((attributes[name], operation, 0) for name in ports)
        graph = MatchingGraph.from_table(payloads, edges)

        exhaustive = {_target_route(assignment, "x") for assignment in _exhaustive_candidates(graph, target="x")}
        pruned = {_target_route(assignment, "x") for assignment in search.candidate_assignments(graph, {}, output="x")}
        assert pruned == exhaustive, f"Target route missing for {relations!r}"


def test_failed_preferred_producer_keeps_other_route_available() -> None:
    @equation
    def alternative(x: float, a: float) -> bool:
        return x == a * 2

    graph = MatchingGraph.from_table(["x", x, alternative], [(0, 1, 1), (0, 2, 1)])

    failures: dict[PlanStep, RealizationFailure] = {}
    candidates = search.candidate_assignments(graph, failures, output="x")
    first = next(candidates)
    failures[PlanStep(operation=first["x"], output="x")] = RealizationFailure(
        failed_plan_step=PlanStep(operation=first["x"], output="x")
    )
    assert any(candidate.get("x") is not first["x"] for candidate in candidates)
