"""Relative references reuse the coordinate tensor gather and scatter operators."""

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
    coordinate_offset,
    domain,
    equation,
    field,
    preview,
    system,
    tensor,
)
from bilt.core._domain_registry import DomainRegistry
from bilt.core._evaluation_context import EvaluationContext
from bilt.errors import BiltAnalysisError, BiltDomainRegistryError, BiltPreviewError
from bilt.symbolic._expressions import tensor_symbol_expr
from bilt.symbolic._operator_semantics import BiltOperatorSemanticsError, SymbolCoordinate, describe_expression

if typing.TYPE_CHECKING:
    from bilt._backend import Backend

CELL = axis("cell")
FACE = axis("face")
UPSTREAM = coordinate_offset(CELL)
DOWNSTREAM = coordinate_offset(CELL, offset=1)


@system
class Difference(metaclass=Interface):
    face_values: Tensor = field()
    cell_values: Tensor = field()


with preview("coordinate_connectivity"):

    @equation
    def difference(face_values: Tensor, cell_values: Tensor) -> bool:
        return cell_values == face_values.sel(FACE, UPSTREAM) - face_values.sel(FACE, DOWNSTREAM)


@system
class Scatter(metaclass=Interface):
    cell_values: Tensor = field()
    face_values: Tensor = field()


with preview("coordinate_connectivity"):

    @equation
    def transpose(cell_values: Tensor, face_values: Tensor) -> bool:
        return face_values == cell_values.sum(CELL, group_by=UPSTREAM, into=FACE) - cell_values.sum(
            CELL, group_by=DOWNSTREAM, into=FACE
        )


@pytest.mark.parametrize("backend", (PYTHON_BACKEND, JAX_BACKEND), ids=("python", "jax"))
def test_same_equations_work_at_different_resolutions(backend: Backend) -> None:
    with backend, Implementation(Difference, [difference]), Implementation(Scatter, [transpose]):
        for count in (2, 5, 1):
            # Distinct labels emphasize that the offsets refer to positions,
            # not to arithmetic on the coordinate labels.
            with EvaluationContext() as evaluation:
                evaluation.domains.bind(coordinate_axis(CELL, (f"c{i}" for i in range(count))))
                evaluation.domains.bind(coordinate_axis(FACE, (f"f{i}" for i in range(count + 1))))
                p = np.arange(count + 1, dtype=float) ** 2
                q = np.arange(1, count + 1, dtype=float)
                selected = Difference(face_values=tensor(p, over=FACE)).cell_values
                grouped = Scatter(cell_values=tensor(q, over=CELL)).face_values
                assert selected.domain == domain(CELL)
                assert grouped.domain == domain(FACE)
                np.testing.assert_allclose(selected.values, -np.diff(p))
                np.testing.assert_allclose(grouped.values, np.r_[q, 0.0] - np.r_[0.0, q])
                assert float(np.dot(selected.values, q)) == pytest.approx(float(np.dot(p, grouped.values)))


def test_relative_dependencies_and_transpose_share_connectivity() -> None:
    with preview("coordinate_connectivity"):
        gather = tensor_symbol_expr("face").sel(FACE, DOWNSTREAM)
        scatter = tensor_symbol_expr("cell").sum(CELL, group_by=DOWNSTREAM, into=FACE)
    forward = describe_expression(gather.tree, {"face": domain(FACE)})
    reverse = describe_expression(scatter.tree, {"cell": domain(CELL)})
    registry = DomainRegistry()
    registry.bind(coordinate_axis(CELL, range(3)))
    registry.bind(coordinate_axis(FACE, range(4)))
    assert tuple(forward.dependencies((1,), registry)) == (SymbolCoordinate("face", (2,)),)
    assert tuple(reverse.dependencies((2,), registry)) == (SymbolCoordinate("cell", (1,)),)
    assert tuple(reverse.dependencies((0,), registry)) == ()
    fwd, rev = forward.operand_relations[0], reverse.operand_relations[0]
    assert fwd is not None
    assert rev is not None
    assert fwd.coordinate_operator == rev.coordinate_operator


@pytest.mark.parametrize("offset", (-1, 2))
def test_invalid_offsets_are_not_wrapped_or_clipped(offset: int) -> None:
    with preview("coordinate_connectivity"):
        expression = tensor_symbol_expr("face").sel(FACE, coordinate_offset(CELL, offset=offset))
    semantics = describe_expression(expression.tree, {"face": domain(FACE)})
    registry = DomainRegistry()
    registry.bind(coordinate_axis(CELL, range(3)))
    registry.bind(coordinate_axis(FACE, range(4)))
    with pytest.raises(BiltDomainRegistryError, match="outside"):
        tuple(semantics.dependencies((1,), registry))


def test_relative_reference_is_compact() -> None:
    assert DOWNSTREAM.offset == 1
    assert DOWNSTREAM.axis == CELL


def test_relative_references_require_preview() -> None:
    values = tensor_symbol_expr("values")
    with pytest.raises(BiltPreviewError, match="coordinate_connectivity"):
        values.sel(FACE, DOWNSTREAM)
    with pytest.raises(BiltPreviewError, match="coordinate_connectivity"):
        values.sum(CELL, group_by=DOWNSTREAM, into=FACE)


PERIODIC = coordinate_offset(CELL, offset=-7, boundary="periodic")
NEXT = coordinate_offset(CELL, offset=1, boundary="periodic")


with preview("coordinate_connectivity"):

    @equation
    def shift(face_values: Tensor, cell_values: Tensor) -> bool:
        return cell_values == face_values.sel(CELL, PERIODIC)

    @equation
    def unshift(face_values: Tensor, cell_values: Tensor) -> bool:
        return face_values == cell_values.sum(CELL, group_by=PERIODIC, into=CELL)

    @equation
    def forward_difference(face_values: Tensor, cell_values: Tensor) -> bool:
        return cell_values == face_values.sel(CELL, NEXT) - face_values


@pytest.mark.parametrize("backend", (PYTHON_BACKEND, JAX_BACKEND), ids=("python", "jax"))
def test_periodic_shift_and_transpose(backend: Backend) -> None:
    with backend, Implementation(Difference, [shift]), Implementation(Scatter, [unshift]):
        for size in (5, 1, 3):
            data = np.arange(size, dtype=float)
            shifted = Difference(face_values=tensor(data, over=CELL)).cell_values
            np.testing.assert_array_equal(shifted.values, np.roll(data, 7))
            assert shifted.domain == domain(CELL)
            assert shifted.values.sum() == data.sum()
            restored = Scatter(cell_values=shifted).face_values
            np.testing.assert_array_equal(restored.values, data)


def test_periodic_labels_preserve_order_and_difference_telescopes() -> None:
    with preview("coordinate_connectivity"), Implementation(Difference, [forward_difference]):
        data = tensor({"west": 2.0, "centre": 5.0, "east": 4.0}, over=CELL)
        result = Difference(face_values=data).cell_values
        assert result.coordinate_axes == data.coordinate_axes
        np.testing.assert_array_equal(result.values, [3, -1, -2])
        assert result.values.sum() == 0


def test_periodic_structural_neighbours_and_repeated_destinations() -> None:
    with preview("coordinate_connectivity"):
        gather = tensor_symbol_expr("face").sel(FACE, NEXT)
        scatter = tensor_symbol_expr("cell").sum(CELL, group_by=NEXT, into=FACE)
        shifted = tensor_symbol_expr("cell").sel(CELL, NEXT)
    bindings = DomainRegistry()
    bindings.bind(coordinate_axis(CELL, range(5)))
    bindings.bind(coordinate_axis(FACE, range(3)))
    forward = describe_expression(gather.tree, {"face": domain(FACE)})
    reverse = describe_expression(scatter.tree, {"cell": domain(CELL)})
    same = describe_expression(shifted.tree, {"cell": domain(CELL)})
    assert tuple(forward.dependencies((2,), bindings)) == (SymbolCoordinate("face", (0,)),)
    assert tuple(reverse.dependencies((1,), bindings)) == (
        SymbolCoordinate("cell", (0,)),
        SymbolCoordinate("cell", (3,)),
    )
    assert tuple(same.dependencies((4,), bindings)) == (SymbolCoordinate("cell", (0,)),)


def test_periodic_requires_nonempty_target_and_explicit_policy() -> None:
    with pytest.raises(ValueError, match="boundary"):
        coordinate_offset(CELL, boundary=typing.cast("typing.Any", "clip"))
    with preview("coordinate_connectivity"):
        expr = tensor_symbol_expr("face").sel(FACE, NEXT)
    registry = DomainRegistry()
    registry.bind(coordinate_axis(CELL, range(1)))
    registry.bind(coordinate_axis(FACE, ()))
    semantics = describe_expression(expr.tree, {"face": domain(FACE)})
    with pytest.raises(BiltDomainRegistryError, match="empty axis"):
        tuple(semantics.dependencies((0,), registry))


@pytest.mark.parametrize("backend", (PYTHON_BACKEND, JAX_BACKEND), ids=("python", "jax"))
def test_cross_axis_periodic_map_accumulates_wrapped_references(backend: Backend) -> None:
    with preview("coordinate_connectivity"):

        @equation
        def gather(face_values: Tensor, cell_values: Tensor) -> bool:
            return cell_values == face_values.sel(FACE, NEXT)

        @equation
        def scatter(cell_values: Tensor, face_values: Tensor) -> bool:
            return face_values == cell_values.sum(CELL, group_by=NEXT, into=FACE)

    with backend, Implementation(Difference, [gather]), Implementation(Scatter, [scatter]), EvaluationContext() as ev:
        ev.domains.bind(coordinate_axis(CELL, range(5)))
        ev.domains.bind(coordinate_axis(FACE, range(3)))
        result = Difference(face_values=tensor([1.0, 2.0, 3.0], over=FACE)).cell_values
        np.testing.assert_array_equal(result.values, [2, 3, 1, 2, 3])
        accumulated = Scatter(cell_values=result).face_values
        np.testing.assert_array_equal(accumulated.values, [1, 4, 6])


def test_only_periodic_offsets_can_replace_the_selected_axis() -> None:
    with preview("coordinate_connectivity"):
        for mapping in (UPSTREAM, tensor([1, 0], over=CELL)):
            expr = tensor_symbol_expr("cell").sel(CELL, mapping)
            with pytest.raises(BiltOperatorSemanticsError, match="distinct result axis"):
                describe_expression(expr.tree, {"cell": domain(CELL)})
        collision = tensor_symbol_expr("both").sel(FACE, NEXT)
        with pytest.raises(BiltOperatorSemanticsError, match="distinct result axis"):
            describe_expression(collision.tree, {"both": domain(FACE, CELL)})


def test_cyclic_neighbour_constraint_is_not_solved_pointwise() -> None:
    with preview("coordinate_connectivity"):

        @equation
        def cyclic(face_values: Tensor, cell_values: Tensor) -> bool:
            return cell_values == 0.5 * cell_values.sel(CELL, NEXT) + face_values

    with Implementation(Difference, [cyclic]), pytest.raises(BiltAnalysisError, match="Cannot compute cell_values"):
        _ = Difference(face_values=tensor([1.0, 0.0, 0.0], over=CELL)).cell_values
