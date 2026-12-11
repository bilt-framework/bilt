"""Partial inputs select the bounded coordinate planner and linear execution."""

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
from bilt.core._structural_analysis._compact_incidence import UnknownCoordinate
from bilt.errors import BiltLinearSolveError

if typing.TYPE_CHECKING:
    from bilt._backend import Backend

NODE = axis("node")
LAYOUT = domain(NODE)


@system
class Copy(metaclass=Interface):
    values: Tensor = field()
    result: Tensor = field()


@equation
def copy_values(values: typing.Annotated[Tensor, LAYOUT], result: typing.Annotated[Tensor, LAYOUT]) -> bool:
    return result == values


def test_partial_plan_is_cached_by_pattern_not_values() -> None:
    implementation = Implementation(Copy, [copy_values])
    axes = (coordinate_axis(NODE, range(3)),)
    with preview("coordinate_connectivity"):
        values = tensor({0: 1.0, 2: 2.0}, over=NODE, partial=True)
        result = tensor({1: 3.0}, over=NODE, partial=True)
        changed = tensor({0: 7.0, 2: 9.0}, over=NODE, partial=True)
        swapped_values = tensor({1: 1.0}, over=NODE, partial=True)
        swapped_result = tensor({0: 2.0, 2: 3.0}, over=NODE, partial=True)
    plan = implementation.coordinate_plan({"values": values, "result": result}, "result", axes=axes)
    assert plan is implementation.coordinate_plan({"values": changed, "result": result}, "result", axes=axes)
    outputs = {step.output for block in plan.blocks for step in block}
    assert outputs == {UnknownCoordinate("result", (0,)), UnknownCoordinate("result", (2,))}
    swapped = implementation.coordinate_plan({"values": swapped_values, "result": swapped_result}, "result", axes=axes)
    assert swapped is not plan
    assert {step.output for block in swapped.blocks for step in block} == {UnknownCoordinate("result", (1,))}


@pytest.mark.parametrize("backend", (PYTHON_BACKEND, JAX_BACKEND))
def test_partial_system_dispatches_to_coordinate_planning(backend: Backend) -> None:
    make_copy = typing.cast("typing.Callable[..., Copy]", Copy)
    with preview("coordinate_connectivity"):
        values = tensor({0: 1.0}, over=NODE, partial=True)
        result = tensor({1: 2.0}, over=NODE, partial=True)
        model = make_copy(values=values, result=result, axes=(coordinate_axis(NODE, (0, 1)),))
    with backend, Implementation(Copy, [copy_values]):
        np.testing.assert_allclose(model.result.values, [1.0, 2.0])
        np.testing.assert_allclose(model.values.values, [1.0, 2.0])
        assert model.result.coordinate_axes == (coordinate_axis(NODE, (0, 1)),)


@pytest.mark.parametrize("backend", (PYTHON_BACKEND, JAX_BACKEND))
def test_known_only_rows_are_checked(backend: Backend) -> None:
    make_copy = typing.cast("typing.Callable[..., Copy]", Copy)
    with preview("coordinate_connectivity"):
        values = tensor({0: 1.0, 1: 2.0}, over=NODE, partial=True)
        result = tensor({0: 3.0}, over=NODE, partial=True)
        model = make_copy(values=values, result=result, axes=(coordinate_axis(NODE, (0, 1)),))
    with backend, Implementation(Copy, [copy_values]), pytest.raises(BiltLinearSolveError, match="inconsistent"):
        _ = model.result
