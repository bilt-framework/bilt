"""Gather and scatter share a symbolic coordinate operator."""

import typing

import numpy as np
import pytest

from bilt import (
    JAX_BACKEND,
    PYTHON_BACKEND,
    Implementation,
    Interface,
    Tensor,
    axis,
    coordinate_axis,
    domain,
    equation,
    field,
    preview,
    system,
    tensor,
)
from bilt.core._evaluation_context import EvaluationContext
from bilt.symbolic._expressions import tensor_symbol_expr
from bilt.symbolic._operator_semantics import describe_expression

if typing.TYPE_CHECKING:
    from bilt._backend import Backend

FACE = axis("face")
CELL = axis("cell")
UPSTREAM = tensor(["inlet", "middle", "inlet"], over=CELL)


@system
class Selection(metaclass=Interface):
    temperature: Tensor = field()
    selected: Tensor = field()


@system
class GroupedSum(metaclass=Interface):
    values: Tensor = field()
    grouped: Tensor = field()


def test_gather_and_grouped_sum_share_one_symbolic_operator() -> None:
    with preview("coordinate_connectivity"):
        gather = tensor_symbol_expr("temperature").sel(FACE, UPSTREAM)
        scatter = tensor_symbol_expr("values").sum(CELL, group_by=UPSTREAM, into=FACE)
    gather_semantics = describe_expression(gather.tree, {"temperature": domain(FACE)})
    scatter_semantics = describe_expression(scatter.tree, {"values": domain(CELL)})
    forward, reverse = gather_semantics.operand_relations[0], scatter_semantics.operand_relations[0]
    assert forward is not None
    assert reverse is not None
    assert forward.coordinate_operator is not None
    assert forward.coordinate_operator == reverse.coordinate_operator
    assert not forward.transposed
    assert reverse.transposed
    with EvaluationContext() as evaluation:
        evaluation.domains.bind(coordinate_axis(FACE, ("inlet", "middle", "outlet")))
        evaluation.domains.bind(coordinate_axis(CELL, ("first", "second", "third")))
        resolved = evaluation.domains.resolve_coordinate_operator(forward.coordinate_operator)
        assert reverse.coordinate_operator is not None
        assert resolved is evaluation.domains.resolve_coordinate_operator(reverse.coordinate_operator)
        assert resolved.positions == (0, 1, 0)
        assert resolved.groups == ((0, 2), (1,), ())


@pytest.mark.parametrize("backend", (PYTHON_BACKEND, JAX_BACKEND), ids=("python", "jax"))
def test_gather_and_grouped_sum_are_numerical_transposes(backend: Backend) -> None:
    with preview("coordinate_connectivity"):
        named = tensor({"first": "inlet", "second": "middle", "third": "inlet"}, over=CELL)

        @equation
        def select_named(temperature: Tensor, selected: Tensor) -> bool:
            return selected == temperature.sel(FACE, named)

        @equation
        def group_named(values: Tensor, grouped: Tensor) -> bool:
            return grouped == values.sum(CELL, group_by=named, into=FACE)

    face = coordinate_axis(FACE, ("outlet", "middle", "inlet"))
    cell = coordinate_axis(CELL, ("third", "first", "second"))
    p = np.array([11.0, 13.0, 17.0])
    i = np.array([2.0, 3.0, 5.0])
    with (
        EvaluationContext() as evaluation,
        backend,
        Implementation(Selection, [select_named]),
        Implementation(GroupedSum, [group_named]),
    ):
        evaluation.domains.bind(face)
        evaluation.domains.bind(cell)
        gathered = Selection(temperature=tensor(p, over=FACE)).selected.values
        scattered = GroupedSum(values=tensor(i, over=CELL)).grouped.values
    np.testing.assert_allclose(gathered, [17.0, 17.0, 13.0])
    np.testing.assert_allclose(scattered, [0.0, 5.0, 5.0])
    assert float(np.dot(gathered, i)) == pytest.approx(float(np.dot(p, scattered)))
