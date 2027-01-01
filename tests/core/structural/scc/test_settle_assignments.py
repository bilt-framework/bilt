import typing

import pytest
import rustworkx as rx

from bilt import Implementation, Interface, equation, field, system, transform
from bilt._backend._python._backend import PYTHON_BACKEND
from bilt._native import NativeLocalMatching, NativePlanningSession
from bilt.core._structural_analysis._causalization_block_solver import _settle_assignments as settlement
from bilt.core._structural_analysis._causalization_block_solver._backend import CausalizationStructuralAnalyzer
from bilt.core._structural_analysis._causalization_block_solver._errors import BiltOverconstrainedError
from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import FullIncidenceGraph
from bilt.core._structural_analysis._causalization_block_solver._matching import LocalCandidate
from bilt.core._sub_system import SubSystemConstituent
from bilt.core._system import _implementation as implementation_module

if typing.TYPE_CHECKING:
    import collections.abc

    from bilt.core._model_constituent import BiltModelConstituent
    from bilt.core._structural_analysis._plan import PlanStep


def _settle_route(
    assignments: collections.abc.Mapping[str, BiltModelConstituent],
    available: set[str],
    *,
    target: str,
    preferred_boundaries: settlement.PreferredChildBoundaries = None,
) -> tuple[tuple[PlanStep, ...], frozenset[str]]:
    incidence = FullIncidenceGraph(dict.fromkeys(assignments.values()))
    pairs = []
    for output, operation in assignments.items():
        source = incidence.source_id(operation)
        assert source is not None
        pairs.append((incidence.planning_ids[output], source))
    session = NativePlanningSession(incidence.native, list(available))
    candidate = LocalCandidate(incidence, NativeLocalMatching(pairs), session=session)
    result, _ = settlement.settled_blocks(
        candidate, available, PYTHON_BACKEND, targets=(target,), preferred_boundaries=preferred_boundaries
    )
    if isinstance(result, str):
        return (), frozenset({result})
    return tuple(step for steps, _ in result for step in steps), frozenset()


def _settled_dependency_graph(
    steps: collections.abc.Collection[PlanStep], available: set[str]
) -> tuple[rx.PyDiGraph, dict[str, set[str]]]:
    """Independently inspect all returned settlement steps, including missing inputs."""
    graph = rx.PyDiGraph(multigraph=False)
    nodes = {step.output: graph.add_node(step) for step in steps}
    unresolved: dict[str, set[str]] = {}
    for step in steps:
        for name in set(step.consumed) - available:
            if name in nodes:
                graph.add_edge(nodes[name], nodes[step.output], None)
            else:
                unresolved.setdefault(step.output, set()).add(name)
    return graph, unresolved


@system
class Child(metaclass=Interface):
    a: float = field()
    b: float = field()
    c: float = field()


@pytest.fixture(autouse=True)
def _causalization_children(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(implementation_module, "CausalizationStructuralAnalyzer", CausalizationStructuralAnalyzer)


@pytest.fixture
def child() -> SubSystemConstituent:
    @transform
    def b(a: float) -> float:
        return a * 2

    @equation
    def relation(b: float, c: float) -> bool:
        return c == b + 1

    return SubSystemConstituent(
        name="child",
        implementation=Implementation(Child, [b, relation]),
    )


@pytest.mark.parametrize("input_port", ("a", "b"))
def test_settlement_selects_a_route_from_offered_child_ports(
    child: SubSystemConstituent,
    input_port: str,
) -> None:
    steps, rejected = _settle_route(
        {"child.c": child},
        {f"child.{input_port}", "unrelated"},
        target="child.c",
    )

    assert len(steps) == 1
    assert steps[0].operation is child
    assert steps[0].output == "child.c"
    assert steps[0].child_inputs == frozenset({input_port})
    assert steps[0].consumed == (f"child.{input_port}",)
    assert rejected == frozenset()


def test_nested_input_query_does_not_construct_python_steps(
    child: SubSystemConstituent, monkeypatch: pytest.MonkeyPatch
) -> None:
    @equation
    def supply(source: float, child: Child) -> bool:
        return child.a == source

    def forbidden(*_: object, **__: object) -> typing.Never:
        pytest.fail("An acyclic route query should not construct a Python plan step.")

    monkeypatch.setattr(settlement, "PlanStep", forbidden)
    analyser = CausalizationStructuralAnalyzer([child, supply], PYTHON_BACKEND)
    assert analyser.required_inputs_for_target({"source", "unused"}, "child.c") == frozenset({"source"})


def test_settlement_accepts_a_parent_producer_for_a_child_input(
    child: SubSystemConstituent,
) -> None:
    @equation
    def supply(source: float, child: Child) -> bool:
        return child.a == source

    steps, rejected = _settle_route(
        {"child.a": supply, "child.c": child},
        {"source"},
        target="child.c",
    )
    graph, unresolved = _settled_dependency_graph(steps, {"source"})

    assert rejected == frozenset()
    assert unresolved == {}
    assert {(graph[source].output, graph[target].output) for source, target in graph.edge_list()} == {
        ("child.a", "child.c")
    }


def test_settlement_recurses_through_nested_subsystems(
    child: SubSystemConstituent,
) -> None:
    @system
    class Outer(metaclass=Interface):
        source: float = field()
        result: float = field()

    @equation
    def supply(source: float, inner: Child) -> bool:
        return inner.a == source

    @equation
    def result_relation(result: float, inner: Child) -> bool:
        return result == inner.c

    outer = SubSystemConstituent(
        name="outer",
        implementation=Implementation(
            Outer,
            [supply, result_relation],
            internal_implementations={"inner": child.implementation},
        ),
    )

    steps, rejected = _settle_route(
        {"outer.result": outer},
        {"outer.source"},
        target="outer.result",
    )

    assert len(steps) == 1
    assert steps[0].child_inputs == frozenset({"source"})
    assert steps[0].consumed == ("outer.source",)
    assert rejected == frozenset()


def test_target_settlement_skips_unrelated_children(
    child: SubSystemConstituent, monkeypatch: pytest.MonkeyPatch
) -> None:
    @transform
    def result(a: float) -> float:
        return a + 1

    def forbidden(*_: object, **__: object) -> typing.Never:
        pytest.fail("Unrelated child outputs must not be queried.")

    monkeypatch.setattr(SubSystemConstituent, "required_inputs_for", forbidden)
    steps, rejected = _settle_route({"result": result, "child.c": child}, {"a"}, target="result")
    assert tuple(step.output for step in steps) == ("result",)
    assert not rejected


@pytest.mark.parametrize("reverse", (False, True))
def test_target_settlement_connects_parent_inputs_and_multiple_child_outputs(
    child: SubSystemConstituent, *, reverse: bool
) -> None:
    @transform
    def z(source: float) -> float:
        return source * 2

    @equation
    def supply(z: float, child: Child) -> bool:
        return child.a == z

    @equation
    def combined(answer: float, child: Child) -> bool:
        return answer == child.b + child.c

    assignments = {"answer": combined, "child.a": supply, "child.b": child, "child.c": child, "z": z}
    if reverse:
        assignments = dict(reversed(tuple(assignments.items())))
    steps, rejected = _settle_route(assignments, {"source"}, target="answer")
    by_output = {step.output: step for step in steps}
    assert by_output["child.b"].child_inputs == frozenset({"a"})
    assert by_output["child.c"].child_inputs == frozenset({"b"})
    graph, unresolved = _settled_dependency_graph(steps, {"source"})
    assert not rejected
    assert not unresolved
    assert rx.is_directed_acyclic_graph(graph)
    assert set(by_output) == {"answer", "child.a", "child.b", "child.c", "z"}
    assert {(graph[source].output, graph[target].output) for source, target in graph.edge_list()} == {
        ("z", "child.a"),
        ("child.a", "child.b"),
        ("child.b", "child.c"),
        ("child.b", "answer"),
        ("child.c", "answer"),
    }


def test_target_settlement_preserves_boundary_feedback(child: SubSystemConstituent) -> None:
    @equation
    def feedback(child: Child) -> bool:
        return child.a == child.c / 4

    steps, rejected = _settle_route({"child.a": feedback, "child.c": child}, set(), target="child.c")
    graph, unresolved = _settled_dependency_graph(steps, set())
    assert not rejected
    assert not unresolved
    assert not rx.is_directed_acyclic_graph(graph)
    assert {(graph[source].output, graph[target].output) for source, target in graph.edge_list()} == {
        ("child.a", "child.c"),
        ("child.c", "child.a"),
    }


def test_target_settlement_can_supply_a_boundary_from_a_sibling(child: SubSystemConstituent) -> None:
    left = SubSystemConstituent("left", child.implementation)
    right = SubSystemConstituent("right", child.implementation)

    @equation
    def connect(left: Child, right: Child) -> bool:
        return right.a == left.c

    steps, rejected = _settle_route(
        {"left.c": left, "right.a": connect, "right.c": right}, {"left.a"}, target="right.c"
    )
    graph, unresolved = _settled_dependency_graph(steps, {"left.a"})
    assert not rejected
    assert not unresolved
    assert rx.is_directed_acyclic_graph(graph)
    assert {step.output for step in steps} == {"left.c", "right.a", "right.c"}
    assert {(graph[source].output, graph[target].output) for source, target in graph.edge_list()} == {
        ("left.c", "right.a"),
        ("right.a", "right.c"),
    }


def test_overconstrained_child_route_drops_derived_sibling_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Retry a child route without derived siblings only after an overconstraint."""

    @transform
    def b(a: float) -> float:
        return a * 2

    @equation
    def c(a: float, b: float, c: float) -> bool:
        return c == a + b

    @equation
    def answer(answer: float, child: Child) -> bool:
        return answer == child.b + child.c

    child = SubSystemConstituent("child", Implementation(Child, [b, c]))
    original_validation = settlement.validate_request_structure

    def reject_extra_input(incidence: FullIncidenceGraph, available: set[str], output: str) -> object:
        if output == "c" and {"a", "b"} <= available:
            msg = "A derived sibling would overconstrain this child route."
            raise BiltOverconstrainedError(msg)
        return original_validation(incidence, available, output)

    monkeypatch.setattr(settlement, "validate_request_structure", reject_extra_input)
    assignments = {"answer": answer, "child.a": child, "child.b": child, "child.c": child}
    steps, rejected = _settle_route(assignments, {"child.a"}, target="answer")
    assert not rejected
    by_output = {step.output: step for step in steps}
    assert by_output["child.b"].child_inputs == frozenset({"a"})
    assert by_output["child.c"].child_inputs == frozenset({"a"})


def test_valid_child_route_reuses_derived_sibling_without_discarding_it() -> None:
    """Keep a sibling when the child's own structure accepts it as an input."""

    @transform
    def b(a: float) -> float:
        return a * 2

    @equation
    def c(a: float, b: float, c: float) -> bool:
        return c == a + b

    @equation
    def answer(answer: float, child: Child) -> bool:
        return answer == child.b + child.c

    child = SubSystemConstituent("child", Implementation(Child, [b, c]))
    assignments = {"answer": answer, "child.a": child, "child.b": child, "child.c": child}
    steps, rejected = _settle_route(assignments, {"child.a"}, target="answer")
    assert not rejected
    by_output = {step.output: step for step in steps}
    assert by_output["child.b"].child_inputs == frozenset({"a"})
    assert by_output["child.c"].child_inputs == frozenset({"a", "b"})


def test_explicitly_supplied_sibling_port_is_never_discarded() -> None:
    """A user-provided boundary input remains a constraint, not a cache."""

    @transform
    def b(a: float) -> float:
        return a * 2

    @equation
    def c(a: float, b: float, c: float) -> bool:
        return c == a + b

    child = SubSystemConstituent("child", Implementation(Child, [b, c]))
    steps, rejected = _settle_route({"child.c": child}, {"child.a", "child.b"}, target="child.c")
    assert not rejected
    assert steps[0].child_inputs == frozenset({"a", "b"})


def test_preferred_boundaries_are_local_to_each_settlement() -> None:
    @transform
    def b(a: float) -> float:
        return a * 2

    @transform
    def c(b: float) -> float:
        return b + 1

    child = SubSystemConstituent("child", Implementation(Child, [b, c]))
    assignments = {"child.b": child, "child.c": child}
    for port in ("a", "b"):
        steps, rejected = _settle_route(
            assignments,
            {"child.a"},
            target="child.c",
            preferred_boundaries={"child.c": frozenset({child.qualify(port)})},
        )
        assert not rejected
        assert steps[-1].child_inputs == frozenset({port})
