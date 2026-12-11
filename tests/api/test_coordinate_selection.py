"""Native coordinate selection uses compact structural metadata, not matrices."""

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
from bilt.errors import BiltPreviewError
from bilt.symbolic._expressions import tensor_symbol_expr
from bilt.symbolic._operator_semantics import SymbolCoordinate, describe_expression

if typing.TYPE_CHECKING:
    from bilt._backend import Backend

FACE = axis("face")
CELL = axis("cell")
CASE = axis("case")
UPSTREAM = tensor(["inlet", "middle", "inlet"], over=CELL)


@system
class Selection(metaclass=Interface):
    temperature: Tensor = field()
    selected: Tensor = field()


with preview("coordinate_connectivity"):

    @equation
    def select_temperature(temperature: Tensor, selected: Tensor) -> bool:
        return selected == temperature.sel(FACE, UPSTREAM)


@pytest.mark.parametrize("backend", (PYTHON_BACKEND, JAX_BACKEND), ids=("python", "jax"))
def test_known_map_preserves_other_axes(backend: Backend) -> None:
    with EvaluationContext() as evaluation, backend, Implementation(Selection, [select_temperature]):
        evaluation.domains.bind(coordinate_axis(FACE, ("inlet", "middle", "outlet")))
        evaluation.domains.bind(coordinate_axis(CELL, ("first", "second", "third")))
        result = Selection(
            temperature=tensor([[300.0, 320.0, 340.0], [310.0, 330.0, 350.0]], over=(CASE, FACE))
        ).selected
    assert set(result.domain.axes) == {CASE, CELL}
    expected = np.array([[300.0, 320.0, 300.0], [310.0, 330.0, 310.0]])
    np.testing.assert_allclose(result.values, expected if result.domain == domain(CASE, CELL) else expected.T)


def test_mapping_dependencies_are_coordinate_specific() -> None:
    with preview("coordinate_connectivity"):
        expression = tensor_symbol_expr("temperature").sel(FACE, UPSTREAM)
    semantics = describe_expression(expression.tree, {"temperature": domain(FACE)})
    with EvaluationContext() as evaluation:
        evaluation.domains.bind(coordinate_axis(FACE, ("inlet", "middle", "outlet")))
        evaluation.domains.bind(coordinate_axis(CELL, ("first", "second", "third")))
        assert semantics.domain == domain(CELL)
        assert tuple(semantics.dependencies((2,), evaluation.domains)) == (SymbolCoordinate("temperature", (0,)),)


def test_large_selector_has_linear_storage() -> None:
    size = 10_000
    selector = tensor(np.arange(size - 1), over=CELL)
    with preview("coordinate_connectivity"):
        expression = tensor_symbol_expr("temperature").sel(FACE, selector)
    semantics = describe_expression(expression.tree, {"temperature": domain(FACE)})
    with EvaluationContext() as evaluation:
        evaluation.domains.bind(coordinate_axis(FACE, range(size)))
        evaluation.domains.bind(coordinate_axis(CELL, range(size - 1)))
        assert tuple(semantics.dependencies((size - 2,), evaluation.domains)) == (
            SymbolCoordinate("temperature", (size - 2,)),
        )


@system
class GroupedSum(metaclass=Interface):
    values: Tensor = field()
    grouped: Tensor = field()


with preview("coordinate_connectivity"):

    @equation
    def grouped_sum(values: Tensor, grouped: Tensor) -> bool:
        return grouped == values.sum(CELL, group_by=UPSTREAM, into=FACE)


@pytest.mark.parametrize("backend", (PYTHON_BACKEND, JAX_BACKEND), ids=("python", "jax"))
def test_grouped_sum_preserves_other_axes_and_empty_groups(backend: Backend) -> None:
    with EvaluationContext() as evaluation, backend, Implementation(GroupedSum, [grouped_sum]):
        evaluation.domains.bind(coordinate_axis(FACE, ("inlet", "middle", "outlet")))
        result = GroupedSum(values=tensor([[2.0, 3.0, 5.0], [7.0, 11.0, 13.0]], over=(CASE, CELL))).grouped
    assert set(result.domain.axes) == {CASE, FACE}
    expected = np.array([[7.0, 3.0, 0.0], [20.0, 11.0, 0.0]])
    np.testing.assert_allclose(result.values, expected if result.domain == domain(CASE, FACE) else expected.T)


def test_grouped_sum_dependencies_are_coordinate_specific() -> None:
    with preview("coordinate_connectivity"):
        expression = tensor_symbol_expr("values").sum(CELL, group_by=UPSTREAM, into=FACE)
    semantics = describe_expression(expression.tree, {"values": domain(CELL)})
    with EvaluationContext() as evaluation:
        evaluation.domains.bind(coordinate_axis(FACE, ("inlet", "middle", "outlet")))
        evaluation.domains.bind(coordinate_axis(CELL, ("first", "second", "third")))
        assert semantics.domain == domain(FACE)
        assert tuple(semantics.dependencies((0,), evaluation.domains)) == (
            SymbolCoordinate("values", (0,)),
            SymbolCoordinate("values", (2,)),
        )
        assert tuple(semantics.dependencies((2,), evaluation.domains)) == ()


def test_coordinate_operators_require_preview() -> None:
    values = tensor_symbol_expr("values")
    with pytest.raises(BiltPreviewError, match="coordinate_connectivity"):
        values.sel(FACE, UPSTREAM)
    with pytest.raises(BiltPreviewError, match="coordinate_connectivity"):
        values.sum(CELL, group_by=UPSTREAM, into=FACE)


def test_existing_tensor_operators_do_not_require_preview() -> None:
    values = tensor_symbol_expr("values")
    ordinary = (values.sel(FACE, "inlet"), values.isel(FACE, 0), values.sum(FACE))
    with preview("coordinate_connectivity"):
        enabled = (values.sel(FACE, "inlet"), values.isel(FACE, 0), values.sum(FACE))
    assert all(a.structurally_equal(b) for a, b in zip(ordinary, enabled, strict=True))
