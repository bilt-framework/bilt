import typing

import pytest

from bilt import Implementation, Interface, equation, field, system, transform
from bilt._backend._errors import BiltUnsupportedNodeError
from bilt._backend._python._backend import PYTHON_BACKEND
from bilt._native import NativeMatchingGraph, NativePlanningSession
from bilt.core._errors import BiltAnalysisError
from bilt.core._evaluation_context import EvaluationContext
from bilt.core._evaluation_request import EvaluationRequest
from bilt.core._structural_analysis._causalization_block_solver import _backend as solver
from bilt.core._structural_analysis._causalization_block_solver import _search as search
from bilt.core._structural_analysis._causalization_block_solver._errors import BiltExecutionPlanError
from bilt.core._structural_analysis._causalization_block_solver._expand_structure import (
    StructuralExpansion,
)
from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import FullIncidenceGraph
from bilt.core._structural_analysis._causalization_block_solver._producer_hints import (
    infer_session_producers,
    preferred_child_boundaries,
)
from bilt.core._structural_analysis._causalization_block_solver._structural_validation import validate_request_structure
from bilt.core._structural_analysis._plan import PlanStep
from bilt.core._sub_system import SubSystemConstituent
from bilt.core._system import _implementation as implementation_module
from bilt.symbolic._domains import Domain

if typing.TYPE_CHECKING:
    import collections.abc

    from bilt._backend import Backend, BackendCallable
    from bilt.core._structural_analysis._causalization_block_solver._matching import LocalCandidate
    from bilt.core._structural_analysis._causalization_block_solver._search import SessionCandidates
    from bilt.core._structural_analysis._causalization_block_solver._settle_assignments import PreferredChildBoundaries
    from bilt.core._structural_analysis._plan import PlanBlock
    from bilt.core._structural_analysis._realize import RealizationFailure


@system
class Ports(metaclass=Interface):
    inlet: float = typing.cast("float", field())
    outlet: float = typing.cast("float", field())
    heat: float = typing.cast("float", field())
    flow: float = typing.cast("float", field())
    capacity: float = typing.cast("float", field())


@equation
def exchange(inlet: float, outlet: float, heat: float, flow: float, capacity: float) -> bool:
    return heat == flow * capacity * (outlet - inlet)


@equation
def supply(inlet: float, left: Ports) -> bool:
    return left.inlet == inlet


@equation
def connection(left: Ports, right: Ports) -> bool:
    return right.inlet == left.outlet


@equation
def discharge(outlet: float, right: Ports) -> bool:
    return outlet == right.outlet


@equation
def left_heat(heat: float, left: Ports) -> bool:
    return left.heat == heat / 2


@equation
def right_heat(heat: float, right: Ports) -> bool:
    return right.heat == heat / 2


@equation
def left_capacity(capacity: float, left: Ports) -> bool:
    return left.capacity == capacity


@equation
def right_capacity(capacity: float, right: Ports) -> bool:
    return right.capacity == capacity


@equation
def left_flow(flow: float, left: Ports) -> bool:
    return left.flow == flow


@equation
def right_flow(flow: float, right: Ports) -> bool:
    return right.flow == flow


def _nested(depth: int, *, reverse: bool = False) -> Implementation:
    implementation = Implementation(Ports, [exchange])
    for _ in range(depth):
        operations = [
            supply,
            left_heat,
            right_heat,
            left_capacity,
            right_capacity,
            connection,
            left_flow,
            right_flow,
            discharge,
        ]
        if reverse:
            operations.reverse()
        implementation = Implementation(
            Ports, operations, internal_implementations=dict.fromkeys(("left", "right"), implementation)
        )
    return implementation


def _refuse_graph_payloads(*_: object, **__: object) -> typing.Never:
    pytest.fail("Local planning must use the request session.")


@pytest.mark.parametrize("depth", (1, 2, 3))
@pytest.mark.parametrize("output", ("inlet", "outlet"))
def test_nested_series_uses_first_candidates_in_each_query(
    monkeypatch: pytest.MonkeyPatch, depth: int, output: str
) -> None:
    monkeypatch.setattr(
        implementation_module, "CausalizationStructuralAnalyzer", solver.CausalizationStructuralAnalyzer
    )
    original = search.candidate_assignments

    def first_only(
        incidence: FullIncidenceGraph,
        session: SessionCandidates | None,
        failures: collections.abc.Mapping[PlanStep, RealizationFailure],
    ) -> collections.abc.Iterator[LocalCandidate]:
        candidates = original(incidence, session, failures)
        first = next(candidates, None)
        if first is not None:
            yield first
        msg = "Reachable series requests should not enumerate alternative matchings."
        raise AssertionError(msg)

    monkeypatch.setattr(search, "candidate_assignments", first_only)
    monkeypatch.setattr(NativeMatchingGraph, "payloads", _refuse_graph_payloads)
    implementation = _nested(depth)
    values = {"heat": 12_000.0, "flow": 2.0, "capacity": 4_000.0}
    values["inlet" if output == "outlet" else "outlet"] = 10.0 if output == "outlet" else 11.5
    request = EvaluationRequest(output=output, input_domains=dict.fromkeys(values, Domain.scalar()))
    with EvaluationContext():
        case = implementation.analyser_for(PYTHON_BACKEND).analyse(request)
        expected = 11.5 if output == "outlet" else 10.0
        assert PYTHON_BACKEND.chain_case(case).callable(**values) == expected


@pytest.mark.parametrize("depth", (1, 2))
def test_preferences_follow_the_current_request_in_both_directions(monkeypatch: pytest.MonkeyPatch, depth: int) -> None:
    monkeypatch.setattr(
        implementation_module, "CausalizationStructuralAnalyzer", solver.CausalizationStructuralAnalyzer
    )
    analyser = _nested(depth).analyser_for(PYTHON_BACKEND)
    shared = {"heat": 12_000.0, "flow": 2.0, "capacity": 4_000.0}
    requests = (("outlet", {"inlet": 10.0}, 11.5), ("inlet", {"outlet": 11.5}, 10.0))
    with EvaluationContext():
        for output, temperature, expected in requests:
            values = shared | temperature
            request = EvaluationRequest(output=output, input_domains=dict.fromkeys(values, Domain.scalar()))
            case = analyser.analyse(request)
            assert PYTHON_BACKEND.chain_case(case).callable(**values) == expected


def test_hint_discovery_failure_preserves_existing_route_query(monkeypatch: pytest.MonkeyPatch) -> None:
    def refused_hint(*_: object, **__: object) -> typing.Never:
        msg = "Cannot discover a preference."
        raise BiltAnalysisError(msg)

    monkeypatch.setattr(
        implementation_module, "CausalizationStructuralAnalyzer", solver.CausalizationStructuralAnalyzer
    )
    implementation = _nested(1)
    monkeypatch.setattr(solver, "StructuralExpansion", refused_hint)
    analyser = implementation.analyser_for(PYTHON_BACKEND)
    available = {"left.outlet", "heat", "flow", "capacity"}
    assert analyser.required_inputs_for_target(available, "outlet") == frozenset(available)


def test_single_child_query_does_not_expand_an_ordering_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_expansion(*_: object, **__: object) -> typing.Never:
        msg = "A single child must keep the existing lightweight ordering."
        raise AssertionError(msg)

    monkeypatch.setattr(
        implementation_module, "CausalizationStructuralAnalyzer", solver.CausalizationStructuralAnalyzer
    )
    child = Implementation(Ports, [exchange])
    parent = Implementation(Ports, [supply], internal_implementations={"left": child})
    monkeypatch.setattr(solver, "StructuralExpansion", unexpected_expansion)
    available = {"left.inlet", "left.heat", "left.flow", "left.capacity"}
    assert parent.analyser_for(PYTHON_BACKEND).required_inputs_for_target(available, "left.outlet") == frozenset(
        available
    )


def test_native_weights_match_local_source_identity_without_decoding_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    @equation
    def relation(a: float, b: float) -> bool:
        return b == a + 1

    @equation
    def other(a: float, b: float) -> bool:
        return b == a + 2

    def refuse_constraints(*_: object) -> typing.Never:
        pytest.fail("Acyclic producer preferences must not decode source rows.")

    monkeypatch.setattr(other, "__bilt_name__", relation.__bilt_name__)
    monkeypatch.setattr(StructuralExpansion, "constraints", refuse_constraints)
    incidence = FullIncidenceGraph([relation, relation, other])
    session = NativePlanningSession(incidence.native, ["a"])
    expansion = StructuralExpansion(incidence, {"a"}, "b", session=session)
    expansion.complete()
    infer_session_producers(expansion, session)
    candidates = search.start_local_search(incidence, {"a"}, "b", search.SessionCandidates(session, preferred=False))
    assert next(search.candidate_assignments(incidence, candidates, {}))["b"] is relation


def test_failed_preferred_direction_still_leaves_alternative_matching() -> None:
    from bilt.core._structural_analysis._realize import RealizationFailure  # noqa: PLC0415

    incidence = _nested(1).structural_analysis().incidence
    available = {"inlet", "heat", "flow", "capacity"}
    planning = NativePlanningSession(incidence.native, list(available))
    expansion = StructuralExpansion(incidence, available, "outlet", session=planning)
    expansion.complete()
    infer_session_producers(expansion, planning)
    session = search.start_local_search(
        incidence, available, "outlet", search.SessionCandidates(planning, preferred=False)
    )
    failures: dict[PlanStep, RealizationFailure] = {}
    candidates = search.candidate_assignments(incidence, session, failures)
    preferred = dict(next(candidates))
    assert preferred["right.inlet"] is connection
    failed = PlanStep(operation=connection, output="right.inlet")
    failures[failed] = RealizationFailure(failed_plan_step=failed)
    assert dict(next(candidates)) == preferred | {"right.inlet": preferred["right.outlet"]}


def _child_chain() -> tuple[Implementation, Implementation]:
    @system
    class Child(metaclass=Interface):
        a: float = field()
        b: float = field()
        c: float = field()

    @system
    class Parent(metaclass=Interface):
        source: float = field()
        answer: float = field()

    @transform
    def b(a: float) -> float:
        return a + 1.0

    @transform
    def c(b: float) -> float:
        return 2.0 * b

    @equation
    def supply_a(source: float, child: Child) -> bool:
        return child.a == source

    @equation
    def total(answer: float, child: Child) -> bool:
        return answer == child.b + child.c

    child = Implementation(Child, [b, c])
    parent = Implementation(Parent, [supply_a, total], internal_implementations={"child": child})
    return parent, child


def test_preferred_boundary_traverses_nested_rows_to_a_supplied_port() -> None:
    @system
    class Pair(metaclass=Interface):
        a: float = field()
        b: float = field()

    @equation
    def relation(a: float, b: float) -> bool:
        return b == 2 * a

    @equation
    def feed(a: float, inner: Pair) -> bool:
        return inner.a == a

    @equation
    def collect(b: float, inner: Pair) -> bool:
        return b == inner.b

    @equation
    def result(answer: float, child: Pair) -> bool:
        return answer == child.b

    inner = Implementation(Pair, [relation])
    outer = Implementation(Pair, [feed, collect], internal_implementations={"inner": inner})
    child = SubSystemConstituent("child", outer)
    incidence = FullIncidenceGraph([child, result])
    structure = validate_request_structure(incidence, {"child.a"}, "answer")
    assert structure is not None

    boundaries = preferred_child_boundaries(structure.expansion, structure.session, "answer")
    assert boundaries == {"child.b": frozenset({"child.a"})}


def _refuse_snapshot(*_: object, **__: object) -> typing.Never:
    pytest.fail("Initial matching and the preferred-child fallback must use native rows.")


@pytest.mark.parametrize(
    ("preferred_inputs", "refused", "expected_compilations"),
    (
        (frozenset(), None, [frozenset({"b"})]),
        (frozenset({"child.a"}), frozenset({"a"}), [frozenset({"a"}), frozenset({"b"})]),
    ),
    ids=("route-discovery", "compilation"),
)
def test_failed_preferred_child_boundary_uses_an_alternative(
    monkeypatch: pytest.MonkeyPatch,
    preferred_inputs: frozenset[str],
    refused: frozenset[str] | None,
    expected_compilations: list[frozenset[str]],
) -> None:
    monkeypatch.setattr(StructuralExpansion, "snapshot", _refuse_snapshot)
    parent, child = _child_chain()
    original_hint = solver.preferred_child_boundaries
    original_plan = solver.planning.plan_blocks
    original_required = SubSystemConstituent.required_inputs_for
    original_evaluation = child.get_evaluation
    offered: list[frozenset[str]] = []
    compiled: list[frozenset[str]] = []

    def defer_answer(  # noqa: PLR0913
        assignments: LocalCandidate,
        available: set[str],
        output: str,
        *,
        backend: Backend,
        preferred_boundaries: PreferredChildBoundaries = None,
        allow_nonlinear: bool = False,
    ) -> tuple[PlanBlock, ...]:
        if output == "answer" and solver.is_child_boundary_probe():
            raise solver.DeferredChildBoundaryError
        return original_plan(
            assignments,
            available,
            output,
            backend=backend,
            preferred_boundaries=preferred_boundaries,
            allow_nonlinear=allow_nonlinear,
        )

    def prefer(
        expansion: StructuralExpansion, session: NativePlanningSession, output: str
    ) -> dict[str, frozenset[str]]:
        boundaries = original_hint(expansion, session, output)
        if boundaries and output == "answer":
            assert boundaries["child.c"] == frozenset({"child.b"})
            boundaries["child.c"] = preferred_inputs
        return boundaries

    def record_required(
        operation: SubSystemConstituent,
        qualified_output: str,
        backend: Backend,
        *,
        within: collections.abc.Iterable[str] | None = None,
    ) -> frozenset[str] | None:
        if qualified_output == "child.c" and within is not None:
            offered.append(frozenset(within))
        return original_required(operation, qualified_output, backend, within=within)

    def compile_child(request: EvaluationRequest, backend: Backend, *, allow_nonlinear: bool = True) -> BackendCallable:
        if request.output == "c":
            boundary = frozenset(request.input_domains)
            compiled.append(boundary)
            if boundary == refused:
                msg = "The backend refused the preferred child route."
                raise BiltExecutionPlanError(msg) from BiltUnsupportedNodeError(msg)
        return original_evaluation(request, backend, allow_nonlinear=allow_nonlinear)

    monkeypatch.setattr(solver.planning, "plan_blocks", defer_answer)
    monkeypatch.setattr(solver, "preferred_child_boundaries", prefer)
    monkeypatch.setattr(SubSystemConstituent, "required_inputs_for", record_required)
    monkeypatch.setattr(child, "get_evaluation", compile_child)
    expected = 9.0
    assert parent.evaluate({"source": 2.0}, "answer", PYTHON_BACKEND) == expected
    assert offered[0] == preferred_inputs
    assert compiled == expected_compilations
