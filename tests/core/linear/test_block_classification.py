"""The shared classifier and compiler preserve local and qualified formulations."""

import typing

import pytest

from bilt import Implementation, Interface, Tensor, axis, equation, field, system, transform
from bilt._backend._python._backend import PYTHON_BACKEND
from bilt.core._evaluation_context import EvaluationContext
from bilt.core._structural_analysis import _realize_block
from bilt.core._structural_analysis._block_classification import classify_coupled_block
from bilt.core._structural_analysis._causalization_block_solver._expanded_planning import plan_candidate
from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import FullIncidenceGraph
from bilt.core._structural_analysis._causalization_block_solver._structural_validation import validate_request_structure
from bilt.core._structural_analysis._linear_block import BiltLinearBlockError, LinearBlock
from bilt.core._structural_analysis._linear_operator import LinearOperatorBlock
from bilt.core._structural_analysis._plan import PlanBlock, PlanStep
from bilt.core._structural_analysis._qualified_block import QualifiedBlock, QualifiedEquation, QualifiedStep
from bilt.core._sub_system import SubSystemConstituent
from bilt.symbolic._algebra._affine import AffineAnalysisError
from bilt.symbolic._domains import Domain

if typing.TYPE_CHECKING:
    from bilt.core._equation import BasicEquation


@equation
def balance(x: float, y: float, p: float) -> bool:
    return x + y == p


@equation
def difference(x: float, y: float, q: float) -> bool:
    return x - y == q


@equation
def product(x: float, y: float, q: float) -> bool:
    return x * y == q


TIME = axis("time")


@equation
def tensor_balance(x: Tensor, y: Tensor, p: Tensor) -> bool:
    return x + y == p


@equation
def aggregate(x: Tensor, y: Tensor, q: Tensor) -> bool:
    return x.sum(TIME) - y == q


@transform
def result(x: float, y: float) -> float:
    return x + y


def _formulation(first: BasicEquation, second: BasicEquation, *, qualified: bool) -> PlanBlock | QualifiedBlock:
    if qualified:
        return QualifiedBlock(
            (QualifiedEquation(first, ("inner",)), QualifiedEquation(second, ("inner",))),
            ("inner.x", "inner.y"),
        )
    return PlanBlock((PlanStep(first, "x"), PlanStep(second, "y")), is_cyclic=True)


@pytest.mark.parametrize("qualified", (False, True))
def test_affine_classification_preserves_source_formulation(*, qualified: bool) -> None:
    block = _formulation(balance, difference, qualified=qualified)
    linear = classify_coupled_block(block)
    prefix = "inner." if qualified else ""
    assert isinstance(linear, LinearBlock)
    assert linear.block is block
    assert linear.unknowns == (prefix + "x", prefix + "y")
    assert linear.inputs == {prefix + "p", prefix + "q"}


@pytest.mark.parametrize("qualified", (False, True))
def test_tensor_operator_classification_preserves_source_formulation(*, qualified: bool) -> None:
    block = _formulation(tensor_balance, aggregate, qualified=qualified)
    linear = classify_coupled_block(block)
    assert isinstance(linear, LinearOperatorBlock)
    assert linear.block is block


@pytest.mark.parametrize("qualified", (False, True))
def test_unsupported_formulation_preserves_cause(*, qualified: bool) -> None:
    block = _formulation(balance, product, qualified=qualified)
    with pytest.raises(BiltLinearBlockError) as raised:
        classify_coupled_block(block)
    assert isinstance(raised.value.__cause__, AffineAnalysisError)


@pytest.mark.parametrize("qualified", (False, True))
def test_realization_classifies_once_and_compiles_the_selected_formulation(
    monkeypatch: pytest.MonkeyPatch,
    *,
    qualified: bool,
) -> None:
    block = _formulation(balance, difference, qualified=qualified)
    calls = []

    def classify(
        candidate: PlanBlock | QualifiedBlock, *, allow_nonlinear: bool = False
    ) -> LinearBlock | LinearOperatorBlock:
        assert not allow_nonlinear
        calls.append(candidate)
        return classify_coupled_block(candidate)

    monkeypatch.setattr(_realize_block, "classify_coupled_block", classify)
    with EvaluationContext():
        solve, x, y = _realize_block.realize_coupled_block(
            block, PYTHON_BACKEND, dict.fromkeys(block.inputs, Domain.scalar()), solution_name="solution"
        )
        value = solve.callable(6.0, 2.0)
        assert x.callable(value) == pytest.approx(4.0)
        assert y.callable(value) == pytest.approx(2.0)
    assert calls == [block]


def test_expanded_plan_orders_qualified_coupled_block_before_consumer() -> None:
    @system
    class Inner(metaclass=Interface):
        x: float = field()
        y: float = field()
        p: float = field()
        q: float = field()
        result: float = field()

    child = SubSystemConstituent("inner", Implementation(Inner, [balance, difference, result]))
    target = "inner.result"
    structure = validate_request_structure(FullIncidenceGraph([child]), {"inner.p", "inner.q"}, target)
    assert structure is not None
    structure.session.start_expanded_search(target)
    candidate = structure.session.next_expanded_plan([])
    assert candidate is not None
    blocks, _ = plan_candidate(structure, candidate)

    coupled, final = blocks
    assert isinstance(coupled, QualifiedBlock)
    assert coupled.unknowns == ("inner.x", "inner.y")
    assert set(coupled.rows) == {QualifiedEquation(balance, ("inner",)), QualifiedEquation(difference, ("inner",))}
    assert final == QualifiedStep(result, ("inner",), target)
