from unittest.mock import patch

import pytest

from bilt import transform
from bilt._backend._python._backend import PYTHON_BACKEND
from bilt._native import plan_dependencies
from bilt.core._structural_analysis._causalization_block_solver import _dependency_planning as planning
from bilt.core._structural_analysis._causalization_block_solver import _settle_assignments as settlement
from bilt.core._structural_analysis._causalization_block_solver._dependency_planning import dependency_blocks
from bilt.core._structural_analysis._causalization_block_solver._errors import BiltExecutionPlanError
from bilt.core._structural_analysis._causalization_block_solver._expanded_planning import plan_blocks as expanded_blocks
from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import FullIncidenceGraph
from bilt.core._structural_analysis._causalization_block_solver._matching import build_matching_graph
from bilt.core._structural_analysis._causalization_block_solver._planning import plan_blocks_many
from bilt.core._structural_analysis._causalization_block_solver._search import candidate_assignments
from bilt.core._structural_analysis._plan import PlanBlock, PlanStep
from bilt.core._structural_analysis._qualified_block import QualifiedStep


@transform
def b(a: float) -> float:
    return a * 2


@transform
def c(b: float) -> float:
    return b + 1


@transform
def d(b: float) -> float:
    return b + 2


@transform
def e(c: float, d: float) -> float:
    return c + d


@transform
def x(y: float, b: float) -> float:
    return y + b


@transform
def y(x: float) -> float:
    return x / 2


@transform
def z(x: float) -> float:
    return x + 1


def _blocks(steps: tuple[PlanStep, ...], available: set[str]) -> tuple[PlanBlock, ...]:
    by_output = {step.output: step for step in steps}
    result = dependency_blocks(by_output, available, tuple(by_output), lambda step: step.consumed)
    assert not isinstance(result, str)
    return tuple(PlanBlock(steps=members, is_cyclic=cyclic) for members, cyclic in result)


def test_blocks_order_a_chain() -> None:
    first = PlanStep(operation=b, output="b")
    second = PlanStep(operation=c, output="c")
    blocks = _blocks((second, first), {"a"})
    assert blocks == (PlanBlock(steps=(first,)), PlanBlock(steps=(second,)))
    assert all(not block.is_cyclic for block in blocks)
    assert blocks[0].inputs == frozenset({"a"})
    assert blocks[1].inputs == frozenset({"b"})


def test_blocks_order_independent_branches_deterministically() -> None:
    steps = (
        PlanStep(operation=e, output="e"),
        PlanStep(operation=d, output="d"),
        PlanStep(operation=c, output="c"),
        PlanStep(operation=b, output="b"),
    )
    blocks = _blocks(steps, {"a"})
    assert tuple(tuple(step.output for step in block.steps) for block in blocks) == (("b",), ("c",), ("d",), ("e",))


def test_blocks_group_a_fully_coupled_system() -> None:
    first = PlanStep(operation=x, output="x")
    second = PlanStep(operation=y, output="y")
    blocks = _blocks((second, first), {"b"})
    assert blocks == (PlanBlock(steps=(first, second), is_cyclic=True),)
    assert blocks[0].outputs == frozenset({"x", "y"})
    assert blocks[0].inputs == frozenset({"b"})
    assert blocks[0].operations == (x, y)


def test_blocks_order_a_coupled_group_between_direct_steps() -> None:
    steps = (
        PlanStep(operation=z, output="z"),
        PlanStep(operation=y, output="y"),
        PlanStep(operation=x, output="x"),
        PlanStep(operation=b, output="b"),
    )
    blocks = _blocks(steps, {"a"})
    assert tuple(tuple(step.output for step in block.steps) for block in blocks) == (("b",), ("x", "y"), ("z",))
    assert tuple(block.is_cyclic for block in blocks) == (False, True, False)
    assert tuple(block.inputs for block in blocks) == (frozenset({"a"}), frozenset({"b"}), frozenset({"x"}))


def test_blocks_preserve_original_step_objects() -> None:
    step = PlanStep(operation=b, output="b")
    blocks = _blocks((step,), {"a"})

    assert blocks[0].steps[0] is step


def test_blocks_leave_dependency_input_unchanged() -> None:
    steps = (PlanStep(operation=x, output="x"), PlanStep(operation=y, output="y"))
    by_output = {step.output: step for step in steps}
    available = {"b"}

    result = dependency_blocks(by_output, available, ("x",), lambda step: step.consumed)

    assert result == (((steps[0], steps[1]), True),)
    assert tuple(by_output.values()) == steps
    assert available == {"b"}


def test_blocks_include_a_singleton_with_a_self_dependency() -> None:
    step = PlanStep(operation=b, output="b")
    assert dependency_blocks({"b": step}, set(), ("b",), lambda _: ("b",)) == (((step,), True),)


def test_empty_graph_has_no_blocks() -> None:
    assert _blocks((), set()) == ()


def test_local_matching_flows_to_ordered_blocks_without_rebuilding_tables() -> None:
    available = {"a"}
    graph = build_matching_graph(FullIncidenceGraph([d, c, b]), available)
    candidate = next(candidate_assignments(graph, {}, output=None))
    qualified = (QualifiedStep(b, ("child",), "child.b"), QualifiedStep(c, ("child",), "child.c"))
    with (
        patch.object(planning, "plan_dependencies", wraps=plan_dependencies) as native,
        patch.object(settlement, "_build_settlement_table", side_effect=AssertionError("Rebuilt native matching")),
    ):
        blocks = plan_blocks_many(candidate, available, ("d", "c"), backend=PYTHON_BACKEND)
        assert tuple(block.steps[0].operation for block in blocks) == (b, c, d)
        native.assert_not_called()
        result = expanded_blocks({step.output: step for step in qualified}, {"child.a"}, "child.c")
        assert result == qualified
        assert result[0] is qualified[0]
        native.assert_called_once()


def test_missing_route_diagnostics_remain_specific_to_the_caller() -> None:
    graph = build_matching_graph(FullIncidenceGraph([c]), set())
    candidate = next(candidate_assignments(graph, {}, output="c"))
    with pytest.raises(BiltExecutionPlanError, match="No supported joint execution route for 'b'"):
        plan_blocks_many(candidate, set(), ("c",), backend=PYTHON_BACKEND)
    qualified = QualifiedStep(c, ("child",), "child.c")
    with pytest.raises(BiltExecutionPlanError, match=r"No expanded primitive producer for 'child\.b'"):
        expanded_blocks({qualified.output: qualified}, set(), qualified.output)
