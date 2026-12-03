"""Candidate-local axis planning using a synthetic joint execution strategy."""

import dataclasses
import typing

import numpy as np
import pytest

from bilt import Implementation, Interface, Quantity, equation, field, system, tensor
from bilt._backend import Backend, BackendCallable, BackendCase
from bilt._backend._errors import BiltBackendError
from bilt._backend._jax._backend import JAX_BACKEND
from bilt._backend._python._backend import PYTHON_BACKEND
from bilt.core._errors import BiltAnalysisError
from bilt.core._evaluation_context import EvaluationContext, current_evaluation
from bilt.core._evaluation_request import EvaluationRequest
from bilt.core._generated_axis import GeneratedAxis
from bilt.core._structural_analysis._generated_axes import GeneratedPlan, realize_generated_plan
from bilt.core._structural_analysis._plan import AnalysisPlan, PlanBlock, PlanStep
from bilt.core._structural_analysis._realize import BlockRealizationFailure, RealizationFailure
from bilt.core._sub_system import SubSystemConstituent
from bilt.core._system._intermediate_reuse import reuse_plan_outputs
from bilt.core._tensors._tensor_alignment import generate_domain_alignment_plan
from bilt.core._tensors._tensors import _TensorBase
from bilt.symbolic._axes import Axis, axis, coordinate_axis
from bilt.symbolic._domains import Domain, domain
from bilt.units.dimensions import MASS
from bilt.units.units import gram, kilogram


@equation
def sum_pair(x: float, y: float, count: float) -> bool:
    return x + y == count


@equation
def difference_pair(x: float, y: float) -> bool:
    return x == y


@equation
def downstream(result: float, time_value: float, x: float, y: float) -> bool:
    return result == time_value + x + y


def _plan(time: Axis) -> AnalysisPlan:
    return AnalysisPlan(
        request=EvaluationRequest(output="result", input_domains={"time_value": domain(time), "count": domain()}),
        blocks=(
            PlanBlock((PlanStep(sum_pair, "x"), PlanStep(difference_pair, "y")), is_cyclic=True),
            PlanBlock((PlanStep(downstream, "result"),)),
        ),
    )


def _synthetic_strategy(
    block: PlanBlock, backend: Backend, known: dict[str, Domain], name: str, generated: Axis
) -> tuple[BackendCallable, ...]:
    del backend, known
    assert block.outputs == {"x", "y"}
    canonical = current_evaluation().canonical_order
    alignment = generate_domain_alignment_plan({"values": domain(generated)}, canonical)

    def produce(count: float) -> np.ndarray:
        size = int(count)
        current_evaluation().domains.bind_axis(coordinate_axis(generated, range(size)))
        values = np.arange(size, dtype=float)
        aligned = PYTHON_BACKEND.apply_alignment({"values": values}, alignment)["values"]
        assert isinstance(aligned, np.ndarray)
        return aligned

    return (
        BackendCallable(name, ("count",), produce),
        BackendCallable("x", (name,), lambda values: values, output_domain=domain(generated)),
        BackendCallable("y", (name,), lambda values: 2 * values, output_domain=domain(generated)),
    )


def _reject_strategy(
    block: PlanBlock, backend: Backend, known: dict[str, Domain], name: str, generated: Axis
) -> tuple[BackendCallable, ...]:
    del block, backend, known, name, generated
    message = "Synthetic candidate rejection."
    raise BiltAnalysisError(message)


def test_candidate_reservations_are_isolated_and_reproducible() -> None:
    time = axis("time")
    with EvaluationContext() as evaluation:
        evaluation.domains.bind_axis(coordinate_axis(time, (0, 1)))
        original_order = evaluation.canonical_order
        rejected = realize_generated_plan(_plan(time), PYTHON_BACKEND, lambda _: _reject_strategy)
        assert isinstance(rejected, BlockRealizationFailure)
        assert evaluation.canonical_order is original_order
        assert current_evaluation() is evaluation

        first = realize_generated_plan(_plan(time), PYTHON_BACKEND, lambda _: _synthetic_strategy)
        second = realize_generated_plan(_plan(time), PYTHON_BACKEND, lambda _: _synthetic_strategy)
        assert isinstance(first, GeneratedPlan)
        assert isinstance(second, GeneratedPlan)
        assert first.generated_axes == second.generated_axes
        assert first.canonical_order == domain(time, *first.generated_axes)
        assert first.case.outputs[-1].domain == first.canonical_order
        assert evaluation.canonical_order is original_order
        assert evaluation.domains.coordinate_signature() == ((time, (0, 1)),)


@pytest.mark.parametrize("count", (1, 2, 5))
def test_selected_strategy_generates_axis_before_lowering(count: int) -> None:
    time = axis("time")
    time_values = np.array([10.0, 20.0])
    with EvaluationContext() as evaluation:
        evaluation.domains.bind_axis(coordinate_axis(time, (0, 1)))
        planned = realize_generated_plan(_plan(time), PYTHON_BACKEND, lambda _: _synthetic_strategy)
        assert isinstance(planned, GeneratedPlan)

        # Replay remains explicit until the cache and lifting integration.
        for generated in planned.generated_axes:
            evaluation.domains.reserve_axis(generated)
        assert evaluation.canonical_order == planned.canonical_order
        alignment = generate_domain_alignment_plan({"time_value": domain(time)}, planned.canonical_order)
        aligned = PYTHON_BACKEND.apply_alignment({"time_value": time_values}, alignment)
        compiled = PYTHON_BACKEND.chain_case(planned.case)
        result = compiled.evaluate(aligned | {"count": count})
        assert isinstance(result, np.ndarray)
        np.testing.assert_allclose(result, time_values[:, None] + 3 * np.arange(count)[None, :])


Mass = typing.Annotated[Quantity, MASS]


@system
class GeneratedMasses(metaclass=Interface):
    count: Mass = field()
    time_value: Mass = field()
    x: Mass = field()
    y: Mass = field()
    result: Mass = field()


@equation
def mass_pair(x: Mass, y: Mass, count: Mass) -> bool:
    return x + y == count


@equation
def mass_difference(x: Mass, y: Mass) -> bool:
    return x == y


@equation
def mass_downstream(result: Mass, time_value: Mass, x: Mass, y: Mass) -> bool:
    return result == time_value + x + y


def test_generated_plan_is_cached_and_lifted_with_units(monkeypatch: pytest.MonkeyPatch) -> None:
    time = axis("time")
    implementation = Implementation(GeneratedMasses, [mass_pair, mass_difference, mass_downstream])
    analyser = implementation.analyser_for(PYTHON_BACKEND)
    plans: list[BackendCase] = []

    def analyse(request: EvaluationRequest) -> BackendCase:
        plan = AnalysisPlan(
            request=request,
            blocks=(
                PlanBlock((PlanStep(mass_pair, "x"), PlanStep(mass_difference, "y")), is_cyclic=True),
                PlanBlock((PlanStep(mass_downstream, "result"),)),
            ),
        )
        planned = realize_generated_plan(plan, PYTHON_BACKEND, lambda _: _synthetic_strategy)
        assert isinstance(planned, GeneratedPlan)
        plans.append(planned.case)
        return planned.case

    monkeypatch.setattr(analyser, "analyse", analyse)
    supplied = tensor([10000.0, 20000.0], over=time, unit=gram)
    with PYTHON_BACKEND, implementation:
        for count in (1, 5, 2):
            instance = GeneratedMasses(count=count * kilogram, time_value=supplied)
            result = instance.result
            generated = plans[0].generated_axes[0]
            assert isinstance(result, _TensorBase)
            assert isinstance(instance.x, _TensorBase)
            assert isinstance(instance.y, _TensorBase)
            assert result.domain == domain(time, generated)
            assert instance.x.domain == instance.y.domain == domain(generated)
            assert result.unit == instance.x.unit == instance.y.unit == kilogram
            np.testing.assert_allclose(result.values, np.array([10.0, 20.0])[:, None] + 3 * np.arange(count)[None, :])
            np.testing.assert_allclose(instance.x.values, np.arange(count))
            np.testing.assert_allclose(instance.y.values, 2 * np.arange(count))

    assert len(plans) == 1
    assert sum(len(contexts) for contexts in implementation._evaluation_cache.values()) == 1  # noqa: SLF001


def test_generated_case_rejects_unsupported_backend_and_cached_branches() -> None:
    time = axis("time")
    with EvaluationContext() as evaluation:
        evaluation.domains.bind_axis(coordinate_axis(time, (0, 1)))
        planned = realize_generated_plan(_plan(time), PYTHON_BACKEND, lambda _: _synthetic_strategy)
        assert isinstance(planned, GeneratedPlan)
        with pytest.raises(BiltBackendError, match="dynamically generated axes"):
            JAX_BACKEND.chain_case(planned.case)
        with pytest.raises(BiltAnalysisError, match="branch provenance"):
            reuse_plan_outputs(planned.case, frozenset({"x"}))


@equation
def other_sum(u: float, v: float, other_count: float) -> bool:
    return u + v == other_count


@equation
def other_difference(u: float, v: float) -> bool:
    return u == v


@equation
def combine(result: float, x: float, y: float, u: float, v: float) -> bool:
    return result == x + y + u + v


def _independent_strategy(
    block: PlanBlock, backend: Backend, known: dict[str, Domain], name: str, generated: Axis
) -> tuple[BackendCallable, ...]:
    del known
    alignment = generate_domain_alignment_plan({"values": domain(generated)}, current_evaluation().canonical_order)

    def produce(count: float) -> object:
        size = int(count)
        current_evaluation().domains.bind_axis(coordinate_axis(generated, range(size)))
        return backend.apply_alignment({"values": np.arange(size, dtype=float)}, alignment)["values"]

    return (
        BackendCallable(name, tuple(sorted(block.inputs)), produce),
        *(
            BackendCallable(output, (name,), lambda values: values, output_domain=domain(generated))
            for output in sorted(block.outputs)
        ),
    )


def test_generated_axis_identity_is_independent_of_matching_and_plan_order() -> None:
    first = PlanBlock((PlanStep(sum_pair, "x"), PlanStep(difference_pair, "y")), is_cyclic=True)
    rematched = PlanBlock((PlanStep(difference_pair, "x"), PlanStep(sum_pair, "y")), is_cyclic=True)
    second = PlanBlock((PlanStep(other_sum, "u"), PlanStep(other_difference, "v")), is_cyclic=True)
    finish = PlanBlock((PlanStep(combine, "result"),))
    request = EvaluationRequest(output="result", input_domains=dict.fromkeys(("count", "other_count"), domain()))
    plan = AnalysisPlan(request, (first, second, finish))
    with EvaluationContext():
        original = realize_generated_plan(plan, PYTHON_BACKEND, lambda _: _independent_strategy)
        reordered = realize_generated_plan(
            dataclasses.replace(plan, blocks=(second, rematched, finish)),
            PYTHON_BACKEND,
            lambda _: _independent_strategy,
        )
        assert isinstance(original, GeneratedPlan)
        assert isinstance(reordered, GeneratedPlan)
        assert original.generated_axes == tuple(reversed(reordered.generated_axes))
        assert len(set(original.generated_axes)) == 2  # noqa: PLR2004

    for candidate in (original, reordered):
        with EvaluationContext() as evaluation, evaluation.generated_execution_scope(candidate.generated_axes):
            actual = PYTHON_BACKEND.chain_case(candidate.case).evaluate({"count": 3, "other_count": 2})
            assert isinstance(actual, np.ndarray)
            expected = 2 * (np.arange(3)[:, None] + np.arange(2)[None, :])
            np.testing.assert_allclose(actual, expected if candidate is original else expected.T)


def test_generated_axis_identity_is_shared_across_output_requests() -> None:
    time = axis("time")
    plan = _plan(time)
    with EvaluationContext():
        first = realize_generated_plan(
            AnalysisPlan(EvaluationRequest(output="x", input_domains={"count": domain()}), plan.blocks[:1]),
            PYTHON_BACKEND,
            lambda _: _synthetic_strategy,
        )
        second = realize_generated_plan(
            AnalysisPlan(EvaluationRequest(output="y", input_domains={"count": domain()}), plan.blocks[:1]),
            PYTHON_BACKEND,
            lambda _: _synthetic_strategy,
        )
        assert isinstance(first, GeneratedPlan)
        assert isinstance(second, GeneratedPlan)
        assert first.generated_axes == second.generated_axes
        generated = first.generated_axes[0]
        assert isinstance(generated, GeneratedAxis)
        assert generated.provenance.unknowns == ("x", "y")
        assert generated != axis(generated.name)


def test_subsystem_planning_paths_distinguish_cached_child_axes(monkeypatch: pytest.MonkeyPatch) -> None:
    implementation = Implementation(GeneratedMasses, [mass_pair, mass_difference, mass_downstream])
    analyser = implementation.analyser_for(PYTHON_BACKEND)
    request = EvaluationRequest(output="x", input_domains={"count": domain()})

    def analyse(request: EvaluationRequest) -> BackendCase:
        plan = AnalysisPlan(
            request, (PlanBlock((PlanStep(mass_pair, "x"), PlanStep(mass_difference, "y")), is_cyclic=True),)
        )
        planned = realize_generated_plan(plan, PYTHON_BACKEND, lambda _: _synthetic_strategy)
        assert isinstance(planned, GeneratedPlan)
        return planned.case

    monkeypatch.setattr(analyser, "analyse", analyse)
    with EvaluationContext() as evaluation, evaluation.planning_scope("parent"):
        with evaluation.planning_scope("left"):
            left = implementation.get_evaluation(request, PYTHON_BACKEND)
        with evaluation.planning_scope("right"):
            right = implementation.get_evaluation(request, PYTHON_BACKEND)
        with evaluation.planning_scope("left"):
            assert implementation.get_evaluation(request, PYTHON_BACKEND) is left
        assert evaluation.planning_path == ("parent",)
        assert left.generated_axes != right.generated_axes
        left_axis, right_axis = left.generated_axes[0], right.generated_axes[0]
        assert isinstance(left_axis, GeneratedAxis)
        assert isinstance(right_axis, GeneratedAxis)
        assert left_axis.provenance.path == ("parent", "left")
        assert right_axis.provenance.path == ("parent", "right")


@system
class BranchPair(metaclass=Interface):
    count: float = field()
    x: float = field()
    y: float = field()


@system
class BranchParent(metaclass=Interface):
    left_count: float = field()
    right_count: float = field()
    result: float = field()


@equation
def connect_left(left_count: float, left: BranchPair) -> bool:
    return left_count == left.count


@equation
def connect_right(right_count: float, right: BranchPair) -> bool:
    return right_count == right.count


@equation
def join_children(result: float, left: BranchPair, right: BranchPair) -> bool:
    return result == left.x + right.y


@equation
def join_correlated(result: float, left: BranchPair) -> bool:
    return result == left.x + left.y


def _child_implementation(monkeypatch: pytest.MonkeyPatch) -> Implementation:
    implementation = Implementation(BranchPair, [sum_pair, difference_pair])
    analyser = implementation.analyser_for(PYTHON_BACKEND)

    def analyse(request: EvaluationRequest) -> BackendCase:
        plan = AnalysisPlan(
            request, (PlanBlock((PlanStep(sum_pair, "x"), PlanStep(difference_pair, "y")), is_cyclic=True),)
        )
        planned = realize_generated_plan(plan, PYTHON_BACKEND, lambda _: _synthetic_strategy)
        assert isinstance(planned, GeneratedPlan)
        return planned.case

    monkeypatch.setattr(analyser, "analyse", analyse)
    return implementation


def _child_step(child: SubSystemConstituent, port: str) -> PlanBlock:
    return PlanBlock((PlanStep(child, child.qualify(port), child_inputs=frozenset({"count"})),))


def test_nested_generated_axes_broadcast_and_reuse_cached_parent(monkeypatch: pytest.MonkeyPatch) -> None:
    child = _child_implementation(monkeypatch)
    left, right = SubSystemConstituent("left", child), SubSystemConstituent("right", child)
    parent = Implementation(
        BranchParent,
        [connect_left, connect_right, join_children],
        internal_implementations={"left": child, "right": child},
    )
    analyser = parent.analyser_for(PYTHON_BACKEND)
    plans: list[BackendCase] = []

    def analyse(request: EvaluationRequest) -> BackendCase:
        plan = AnalysisPlan(
            request,
            (
                PlanBlock((PlanStep(connect_left, "left.count"),)),
                PlanBlock((PlanStep(connect_right, "right.count"),)),
                _child_step(left, "x"),
                _child_step(right, "y"),
                PlanBlock((PlanStep(join_children, "result"),)),
            ),
        )
        planned = realize_generated_plan(plan, PYTHON_BACKEND, lambda _: None)
        assert isinstance(planned, GeneratedPlan)
        plans.append(planned.case)
        return planned.case

    monkeypatch.setattr(analyser, "analyse", analyse)
    for left_count, right_count in ((3, 2), (1, 4), (2, 1)):
        result = parent.evaluate({"left_count": left_count, "right_count": right_count}, "result", PYTHON_BACKEND)
        assert isinstance(result, _TensorBase)
        assert result.domain == domain(*plans[0].generated_axes)
        expected = np.arange(left_count)[:, None] + 2 * np.arange(right_count)[None, :]
        np.testing.assert_allclose(result.values, expected)

    assert len(plans) == 1
    left_axis, right_axis = plans[0].generated_axes
    assert isinstance(left_axis, GeneratedAxis)
    assert isinstance(right_axis, GeneratedAxis)
    assert left_axis.provenance.path[-1] == "left"
    assert right_axis.provenance.path[-1] == "right"
    assert left_axis != right_axis


def test_nested_separate_calls_cannot_claim_correlated_axis(monkeypatch: pytest.MonkeyPatch) -> None:
    child = _child_implementation(monkeypatch)
    left = SubSystemConstituent("left", child)
    request = EvaluationRequest(output="result", input_domains={"left.count": domain()})
    plan = AnalysisPlan(
        request, (_child_step(left, "x"), _child_step(left, "y"), PlanBlock((PlanStep(join_correlated, "result"),)))
    )
    with EvaluationContext() as evaluation:
        original = evaluation.canonical_order
        rejected = realize_generated_plan(plan, PYTHON_BACKEND, lambda _: None)
        assert isinstance(rejected, RealizationFailure)
        assert "branch provenance" in str(rejected.cause)
        assert evaluation.canonical_order is original
