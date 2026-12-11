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
from bilt.errors import BiltDomainRegistryError, BiltPreviewError
from bilt.symbolic._expressions import tensor_symbol_expr
from bilt.symbolic._operator_semantics import SymbolCoordinate, describe_expression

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
