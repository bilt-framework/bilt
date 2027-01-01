import typing

import pytest

from bilt import Implementation, Interface, equation, field, system, transform
from bilt._backend._python._backend import PYTHON_BACKEND
from bilt._native import coupled_components
from bilt.core._evaluation_context import EvaluationContext
from bilt.core._evaluation_request import EvaluationRequest
from bilt.core._structural_analysis._causalization_block_solver import _backend as solver
from bilt.core._structural_analysis._causalization_block_solver import _expanded_planning
from bilt.core._structural_analysis._causalization_block_solver._coupling import coupled_ancestors
from bilt.core._structural_analysis._causalization_block_solver._expanded_search import required_inputs_expanded
from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import FullIncidenceGraph
from bilt.core._structural_analysis._causalization_block_solver._structural_validation import validate_request_structure
from bilt.core._sub_system import SubSystemConstituent
from bilt.symbolic._domains import Domain

if typing.TYPE_CHECKING:
    from bilt.core._model_constituent import BiltModelConstituent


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


def _nested(depth: int) -> Implementation:
    implementation = Implementation(Ports, [total, difference])
    for _ in range(depth):
        inner = SubSystemConstituent("inner", implementation)

        @equation
        def input_a(a: float, inner: Ports) -> bool:
            return a == inner.a

        @equation
        def input_b(b: float, inner: Ports) -> bool:
            return b == inner.b

        @equation
        def output_x(x: float, inner: Ports) -> bool:
            return x == inner.x

        implementation = Implementation(Ports, [inner, input_a, input_b, output_x])
    return implementation


@pytest.mark.parametrize("depth", (1, 2))
def test_child_owned_linear_coupling_is_deferred_to_child(monkeypatch: pytest.MonkeyPatch, depth: int) -> None:
    implementation = _nested(depth)
    # Construct through the existing seam without changing the production default.
    from bilt.core._system import _implementation as implementation_module  # noqa: PLC0415

    monkeypatch.setattr(
        implementation_module, "CausalizationStructuralAnalyzer", solver.CausalizationStructuralAnalyzer
    )
    analyser = implementation.analyser_for(PYTHON_BACKEND)
    request = EvaluationRequest(output="x", input_domains=dict.fromkeys({"a", "b"}, Domain.scalar()))
    with EvaluationContext():
        case = analyser.analyse(request)
        assert PYTHON_BACKEND.chain_case(case).callable(a=4.0, b=2.0) == pytest.approx(3.0)


def _coupled(operations: list[BiltModelConstituent], available: set[str], output: str) -> frozenset[str]:
    structure = validate_request_structure(FullIncidenceGraph(operations), available, output)
    assert structure is not None
    return frozenset(name for block in coupled_ancestors(structure, output) for name in block)


def test_boundary_input_breaks_coupling_and_allows_evaluation() -> None:
    assert not _coupled([total, difference], {"a", "y"}, "x")
    analyser = solver.CausalizationStructuralAnalyzer([total, difference], PYTHON_BACKEND)
    with EvaluationContext():
        case = analyser.analyse(EvaluationRequest(output="x", input_domains=dict.fromkeys({"a", "y"}, Domain.scalar())))
        expected = 3.0
        assert PYTHON_BACKEND.chain_case(case).callable(a=4.0, y=1.0) == expected


def test_input_query_classifies_coupling_before_accepting_a_route() -> None:
    @transform
    def answer(x: float) -> float:
        return x * 2

    @equation
    def nonlinear(x: float, y: float, b: float) -> bool:
        return x * y == b

    linear = solver.CausalizationStructuralAnalyzer([total, difference, answer], PYTHON_BACKEND)
    unsupported = solver.CausalizationStructuralAnalyzer([total, nonlinear, answer], PYTHON_BACKEND)
    assert linear.required_inputs_for_target({"a", "b", "unused"}, "answer") == frozenset({"a", "b"})
    assert unsupported.required_inputs_for_target({"a", "b"}, "answer") is None


def test_expanded_input_query_keeps_qualified_supplies_and_classifies_cycles() -> None:
    @equation
    def nonlinear(x: float, y: float, b: float) -> bool:
        return x * y == b

    @equation
    def consumer(answer: float, offset: float, child: Ports) -> bool:
        return answer == child.x + offset

    available = {"child.a", "child.b", "offset", "unused"}
    for relation, expected in ((difference, frozenset({"child.a", "child.b", "offset"})), (nonlinear, None)):
        child = SubSystemConstituent("child", Implementation(Ports, [total, relation]))
        structure = validate_request_structure(FullIncidenceGraph([child, consumer]), available, "answer")
        assert structure is not None
        assert required_inputs_expanded(structure, "answer") == expected


def test_acyclic_expanded_input_query_skips_python_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*_: object, **__: object) -> typing.Never:
        pytest.fail("An acyclic input query should not construct a qualified step.")

    child = SubSystemConstituent("child", Implementation(Ports, [total]))
    structure = validate_request_structure(FullIncidenceGraph([child]), {"child.a", "child.y"}, "child.x")
    assert structure is not None
    monkeypatch.setattr(_expanded_planning, "QualifiedStep", forbidden)
    assert required_inputs_expanded(structure, "child.x") == frozenset({"child.a", "child.y"})


def test_transform_directions_are_respected() -> None:
    @transform
    def y(a: float) -> float:
        return a + 1

    assert not _coupled([total, y], {"a"}, "x")


def test_qualified_transform_feedback_retains_port_names() -> None:
    @transform
    def x(y: float) -> float:
        return y + 1

    @transform
    def y(x: float) -> float:
        return x + 1

    child = SubSystemConstituent("child", Implementation(Ports, [x, y]))
    assert _coupled([child], set(), "child.x") == frozenset({"child.x", "child.y"})


def test_invalid_native_region_raises_value_error() -> None:
    """Check the Python exception translation, not native graph validation."""
    with pytest.raises(ValueError, match="Invalid square coupling region ID"):
        coupled_components([([1], None)], 0)
