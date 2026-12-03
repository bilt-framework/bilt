"""Exercise deferred axes using synthetic producers, independently of root finding."""

import dataclasses

import numpy as np
import pytest

from bilt import equation
from bilt._backend import BackendCallable
from bilt._backend._python._backend import PYTHON_BACKEND
from bilt.core._evaluation_context import EvaluationContext, current_evaluation
from bilt.core._evaluation_request import EvaluationRequest
from bilt.core._structural_analysis._causalization_block_solver._backend import CausalizationStructuralAnalyzer
from bilt.core._tensors._tensor_alignment import generate_domain_alignment_plan
from bilt.core._tensors._tensors import tensor
from bilt.symbolic._axes import axis, coordinate_axis
from bilt.symbolic._domains import domain


@equation
def downstream(result: float, time_value: float, x: float, y: float, other: float) -> bool:
    return result == time_value + x + y + other


def test_generated_axis_identity_does_not_collide_with_supplied_axis() -> None:
    with EvaluationContext() as evaluation:
        supplied = axis("__bilt_generated_0")
        evaluation.domains.bind_axis(coordinate_axis(supplied, (0,)))
        first = evaluation.domains.reserve_generated_axis()
        second = evaluation.domains.reserve_generated_axis()
        assert len({supplied, first, second}) == 3  # noqa: PLR2004
        assert evaluation.canonical_order == domain(supplied, first, second)


def test_compile_once_before_generated_extents_are_known() -> None:
    time = axis("time")
    time_values = np.array([10.0, 20.0])
    with EvaluationContext() as planning:
        planning.domains.bind_value(tensor(time_values, over=time))
        first = planning.domains.reserve_generated_axis()
        second = planning.domains.reserve_generated_axis()
        domains = {
            "time_value": domain(time),
            "x": domain(first),
            "y": domain(first),
            "other": domain(second),
        }
        canonical = planning.canonical_order
        alignment = generate_domain_alignment_plan(domains, canonical)
        analyser = CausalizationStructuralAnalyzer([downstream], PYTHON_BACKEND)
        case = analyser.analyse(EvaluationRequest(output="result", input_domains=domains))
        assert case.outputs[-1].domain == domain(time, first, second)

    def produce_first(count: int) -> np.ndarray:
        current_evaluation().domains.bind_axis(coordinate_axis(first, range(count)))
        values = np.arange(count, dtype=float)
        return values.reshape(1, count, 1)

    def produce_second(count: int) -> np.ndarray:
        current_evaluation().domains.bind_axis(coordinate_axis(second, range(count)))
        return np.arange(count, dtype=float).reshape(1, 1, count)

    # The two correlated outputs share an axis and one producer. The other
    # producer is independent. All execute inside the ordinary backend pipeline.
    executable = dataclasses.replace(
        case,
        parameters=("time_value", "count_a", "count_b"),
        intermediates=[
            BackendCallable("x", ("count_a",), produce_first, output_domain=domain(first)),
            BackendCallable("y", ("x",), lambda x: 2 * x, output_domain=domain(first)),
            BackendCallable("other", ("count_b",), produce_second, output_domain=domain(second)),
            *case.intermediates,
        ],
    )
    compiled = PYTHON_BACKEND.chain_case(executable)
    for count_a, count_b in ((1, 2), (3, 4), (2, 1)):
        with EvaluationContext() as execution:
            execution.domains.bind_value(tensor(time_values, over=time))
            assert execution.domains.reserve_generated_axis() == first
            assert execution.domains.reserve_generated_axis() == second
            assert execution.canonical_order == canonical
            aligned = PYTHON_BACKEND.apply_alignment({"time_value": time_values}, alignment)
            actual = compiled.evaluate(aligned | {"count_a": count_a, "count_b": count_b})
            expected = time_values[:, None, None] + 3 * np.arange(count_a)[None, :, None]
            expected = expected + np.arange(count_b)[None, None, :]
            assert isinstance(actual, np.ndarray)
            np.testing.assert_allclose(actual, expected)
            assert execution.domains.size(first) == count_a
            assert execution.domains.size(second) == count_b


@pytest.mark.parametrize("count", (1, 2, 5))
def test_symbolic_alignment_is_independent_of_generated_extent(count: int) -> None:
    time = axis("time")
    with EvaluationContext() as evaluation:
        evaluation.domains.bind_axis(coordinate_axis(time, (0, 1)))
        generated = evaluation.domains.reserve_generated_axis()
        plan = generate_domain_alignment_plan({"roots": domain(generated)}, evaluation.canonical_order)
        assert plan.target_to_source_dim_mappings == {"roots": (None, 0)}
        evaluation.domains.bind_axis(coordinate_axis(generated, range(count)))
        values = np.arange(count)
        aligned = PYTHON_BACKEND.apply_alignment({"roots": values}, plan)
        np.testing.assert_array_equal(aligned["roots"], values[None, :])
