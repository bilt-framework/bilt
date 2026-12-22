import typing

import pytest

from bilt import Implementation, Interface, equation, field, system, transform
from bilt._backend._python._backend import PYTHON_BACKEND
from bilt.core._evaluation_context import EvaluationContext
from bilt.core._evaluation_request import EvaluationRequest
from bilt.core._structural_analysis._causalization_block_solver import _backend as solver
from bilt.core._structural_analysis._causalization_block_solver import _planning as planning
from bilt.core._structural_analysis._causalization_block_solver import _search as search
from bilt.core._structural_analysis._causalization_block_solver._coupling import coupled_ancestors
from bilt.core._structural_analysis._causalization_block_solver._errors import (
    BiltExecutionPlanError,
    BiltOverconstrainedError,
    BiltUnderconstrainedError,
)
from bilt.core._structural_analysis._causalization_block_solver._expand_structure import StructuralExpansion
from bilt.core._structural_analysis._causalization_block_solver._expanded_planning import matching_graph
from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import FullIncidenceGraph
from bilt.core._structural_analysis._causalization_block_solver._structural_validation import validate_request_structure
from bilt.core._sub_system import SubSystemConstituent
from bilt.core._system import _implementation as implementation_module
from bilt.symbolic._domains import Domain

if typing.TYPE_CHECKING:
    from bilt._native import NativeExpandedIncidence


@system
class Ports(metaclass=Interface):
    a: float = typing.cast("float", field())
    b: float = typing.cast("float", field())
    x: float = typing.cast("float", field())
    y: float = typing.cast("float", field())


@equation
def total(x: float, y: float, a: float) -> bool:
    return x + y == a


@equation
def difference(x: float, y: float, b: float) -> bool:
    return x - y == b


@equation
def nonlinear_total(x: float, y: float, a: float) -> bool:
    return x * y == a


@equation
def surplus(u: float, v: float, x: float) -> bool:
    return u + v == x


@equation
def explicit(x: float, a: float, b: float) -> bool:
    return x == a + b


@equation
def input_a(a: float, inner: Ports) -> bool:
    return inner.a == a


@equation
def input_b(b: float, inner: Ports) -> bool:
    return inner.b == b


@equation
def output_x(x: float, inner: Ports) -> bool:
    return x == inner.x


@equation
def left_a(a: float, left: Ports) -> bool:
    return left.a == a


@equation
def left_b(b: float, left: Ports) -> bool:
    return left.b == b


@equation
def right_a(a: float, left: Ports, right: Ports) -> bool:
    return right.a == left.x + a


@equation
def right_b(b: float, right: Ports) -> bool:
    return right.b == b


@equation
def combined(x: float, left: Ports, right: Ports) -> bool:
    return x == left.x + right.x


def _nested(depth: int, *, siblings: bool, supported: bool = True) -> Implementation:
    implementation = Implementation(Ports, [total if supported else nonlinear_total, difference, surplus])
    for _ in range(depth):
        if siblings:
            children = [SubSystemConstituent(name, implementation) for name in ("left", "right")]
            implementation = Implementation(Ports, [*children, left_a, left_b, right_a, right_b, combined])
        else:
            inner = SubSystemConstituent("inner", implementation)
            implementation = Implementation(Ports, [inner, input_a, input_b, output_x])
    return implementation


def _unexpected(*_: object, **__: object) -> typing.Never:
    msg = "Rectangular coupled requests must be rejected before execution matching, settlement or realisation."
    raise AssertionError(msg)


@pytest.mark.parametrize("depth", (1, 2))
@pytest.mark.parametrize("siblings", (False, True))
@pytest.mark.parametrize("supported", (False, True))
def test_rectangular_nested_coupling_uses_child_capability(
    monkeypatch: pytest.MonkeyPatch,
    depth: int,
    *,
    siblings: bool,
    supported: bool,
) -> None:
    implementation = _nested(depth, siblings=siblings, supported=supported)
    monkeypatch.setattr(
        implementation_module, "CausalizationStructuralAnalyzer", solver.CausalizationStructuralAnalyzer
    )
    request = EvaluationRequest(output="x", input_domains=dict.fromkeys({"a", "b"}, Domain.scalar()))
    if not supported:
        for owner, name in (
            (search, "candidate_assignments"),
            (planning, "settled_blocks"),
            (solver, "realize_plan"),
        ):
            monkeypatch.setattr(owner, name, _unexpected)
        monkeypatch.setattr(SubSystemConstituent, "required_inputs_for", _unexpected)
        with EvaluationContext(), pytest.raises(BiltExecutionPlanError, match=r"Cannot compute x.*coupled blocks"):
            implementation.analyser_for(PYTHON_BACKEND).analyse(request)
        return
    expected = {(False, 1): 3.0, (False, 2): 3.0, (True, 1): 7.5, (True, 2): 24.375}
    with EvaluationContext():
        case = implementation.analyser_for(PYTHON_BACKEND).analyse(request)
    assert PYTHON_BACKEND.chain_case(case).callable(a=4.0, b=2.0) == pytest.approx(expected[siblings, depth])


@pytest.mark.parametrize("projected_first", (False, True))
@pytest.mark.parametrize("reverse", (False, True))
@pytest.mark.parametrize("same_labels", (False, True))
def test_validation_and_execution_matching_share_expanded_incidence(
    monkeypatch: pytest.MonkeyPatch,
    *,
    reverse: bool,
    same_labels: bool,
    projected_first: bool,
) -> None:
    original = StructuralExpansion.incidence
    calls = 0

    def counted(expansion: StructuralExpansion) -> NativeExpandedIncidence:
        nonlocal calls
        calls += 1
        return original(expansion)

    monkeypatch.setattr(StructuralExpansion, "incidence", counted)
    operations = [total, difference, surplus]
    if same_labels:
        for operation in operations:
            monkeypatch.setattr(operation, "__bilt_name__", "shared")
    if reverse:
        operations.reverse()
    validated = validate_request_structure(FullIncidenceGraph(operations), {"a", "b"}, "x")
    assert validated is not None
    if projected_first:
        with monkeypatch.context() as patch:
            patch.setattr(StructuralExpansion, "snapshot", _unexpected)
            core = validated.well_constraints
        full = validated.snapshot
    else:
        full = validated.snapshot
        with monkeypatch.context() as patch:
            patch.setattr(StructuralExpansion, "constraints", _unexpected)
            core = validated.well_constraints
    assert full.complete
    assert full.attributes - full.available == {"x", "y", "u", "v"}
    well_attributes, _ = validated.incidence.well_determined_region()
    assert set(well_attributes) == {"x", "y"}
    assert {id(row.operation) for row in full.constraints} == {id(total), id(difference), id(surplus)}
    assert {id(row.operation) for row in core} == {id(total), id(difference)}
    assert all(any(row is original for original in full.constraints) for row in core)
    (block,) = coupled_ancestors(validated, "x")
    assert block.keys() == {"x", "y"}
    assert {id(row.operation) for row in block.values()} == {id(total), id(difference)}
    candidates = matching_graph(validated)
    assert tuple(candidates[node] for node in candidates.node_indices()) == ("x", "y", *core)
    assert candidates.weighted_edge_list() == [(2, 0, 1), (2, 1, 1), (3, 0, 1), (3, 1, 1)]
    assert calls == 1


def test_rectangular_acyclic_route_still_executes() -> None:
    analyser = solver.CausalizationStructuralAnalyzer([explicit, surplus], PYTHON_BACKEND)
    request = EvaluationRequest(output="x", input_domains=dict.fromkeys({"a", "b"}, Domain.scalar()))
    with EvaluationContext():
        case = analyser.analyse(request)
        expected = 6.0
        assert PYTHON_BACKEND.chain_case(case).callable(a=4.0, b=2.0) == expected


def test_rectangular_downstream_cycle_does_not_reject_target() -> None:
    @equation
    def first(x: float, y: float, z: float) -> bool:
        return y + z == x

    @equation
    def second(y: float, z: float) -> bool:
        return y - z == 1

    operations = [explicit, first, second, surplus]
    validated = validate_request_structure(FullIncidenceGraph(operations), {"a", "b"}, "x")
    assert validated is not None
    assert not coupled_ancestors(validated, "x")
    (block,) = coupled_ancestors(validated, "y")
    assert block.keys() == {"y", "z"}
    analyser = solver.CausalizationStructuralAnalyzer(operations, PYTHON_BACKEND)
    with EvaluationContext():
        case = analyser.analyse(EvaluationRequest(output="x", input_domains=dict.fromkeys({"a", "b"}, Domain.scalar())))
        expected = 6.0
        assert PYTHON_BACKEND.chain_case(case).callable(a=4.0, b=2.0) == expected


def test_competing_constraints_are_not_hidden_by_core_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    @equation
    def competing(x: float, a: float) -> bool:
        return x == a

    monkeypatch.setattr(solver, "locally_unsupported_blocks", _unexpected)
    analyser = solver.CausalizationStructuralAnalyzer([explicit, competing, surplus], PYTHON_BACKEND)
    request = EvaluationRequest(output="x", input_domains=dict.fromkeys({"a", "b"}, Domain.scalar()))
    with pytest.raises(BiltOverconstrainedError):
        analyser.analyse(request)


def test_underdetermined_target_is_not_a_coupled_execution_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(solver, "locally_unsupported_blocks", _unexpected)
    analyser = solver.CausalizationStructuralAnalyzer([surplus], PYTHON_BACKEND)
    with pytest.raises(BiltUnderconstrainedError):
        analyser.analyse(EvaluationRequest(output="x", input_domains={}))


def test_transform_direction_can_prevent_a_core_proof() -> None:
    @transform
    def x(y: float) -> float:
        return y + 1

    validated = validate_request_structure(FullIncidenceGraph([x, explicit, surplus]), {"a", "b"}, "x")
    assert validated is not None
    assert not coupled_ancestors(validated, "x")

    analyser = solver.CausalizationStructuralAnalyzer([x, explicit, surplus], PYTHON_BACKEND)
    with EvaluationContext():
        case = analyser.analyse(EvaluationRequest(output="x", input_domains=dict.fromkeys({"a", "b"}, Domain.scalar())))
        expected = 6.0
        assert PYTHON_BACKEND.chain_case(case).callable(a=4.0, b=2.0) == expected


def test_directional_feedback_is_found_in_a_rectangular_core() -> None:
    @transform
    def x(y: float) -> float:
        return y + 1

    @transform
    def y(x: float) -> float:
        return x + 1

    validated = validate_request_structure(FullIncidenceGraph([x, y, surplus]), set(), "x")
    assert validated is not None
    (block,) = coupled_ancestors(validated, "x")
    assert block.keys() == {"x", "y"}


def test_shared_children_preserve_distinct_primitive_rows() -> None:
    implementation = _nested(1, siblings=True)
    validated = validate_request_structure(implementation.structural_analysis().incidence, {"a", "b"}, "x")
    assert validated is not None
    rows = [row for row in validated.well_constraints if row.operation is total]
    assert {row.path for row in rows} == {("left",), ("right",)}
    assert len(rows) == len({row.path for row in rows})
