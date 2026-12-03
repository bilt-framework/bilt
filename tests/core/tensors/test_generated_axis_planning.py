"""Candidate-local axis planning using a synthetic joint execution strategy."""

import numpy as np
import pytest

from bilt import equation
from bilt._backend import Backend, BackendCallable
from bilt._backend._python._backend import PYTHON_BACKEND
from bilt.core._errors import BiltAnalysisError
from bilt.core._evaluation_context import EvaluationContext, current_evaluation
from bilt.core._evaluation_request import EvaluationRequest
from bilt.core._structural_analysis._generated_axes import GeneratedPlan, realize_generated_plan
from bilt.core._structural_analysis._plan import AnalysisPlan, PlanBlock, PlanStep
from bilt.core._structural_analysis._realize import BlockRealizationFailure
from bilt.core._tensors._tensor_alignment import generate_domain_alignment_plan
from bilt.symbolic._axes import Axis, axis, coordinate_axis
from bilt.symbolic._domains import Domain, domain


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

    def produce(count: int) -> np.ndarray:
        current_evaluation().domains.bind_axis(coordinate_axis(generated, range(count)))
        values = np.arange(count, dtype=float)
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
