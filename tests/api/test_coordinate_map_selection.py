"""Native coordinate selection uses compact structural metadata, not matrices."""

import numpy as np
import pytest

from bilt import JAX_BACKEND, PYTHON_BACKEND, CoordinateMap, Implementation, Interface, Tensor, axis, coordinate_axis, domain, equation, field, system, tensor
from bilt.core._evaluation_context import EvaluationContext
from bilt.symbolic._expressions import tensor_symbol_expr
from bilt.symbolic._operator_semantics import SymbolCoordinate, describe_expression

FACE = axis("face")
CELL = axis("cell")
CASE = axis("case")
UPSTREAM = CoordinateMap(CELL, ("inlet", "middle", "inlet"))


@system
class Selection(metaclass=Interface):
    temperature: Tensor = field()
    selected: Tensor = field()


@equation
def select_temperature(temperature: Tensor, selected: Tensor) -> bool:
    return selected == temperature.sel(FACE, UPSTREAM)


@pytest.mark.parametrize("backend", (PYTHON_BACKEND, JAX_BACKEND), ids=("python", "jax"))
def test_known_map_preserves_other_axes(backend) -> None:
    with EvaluationContext() as evaluation, backend, Implementation(Selection, [select_temperature]):
        evaluation.domains.bind(coordinate_axis(FACE, ("inlet", "middle", "outlet")))
        evaluation.domains.bind(coordinate_axis(CELL, ("first", "second", "third")))
        result = Selection(temperature=tensor([[300.0, 320.0, 340.0], [310.0, 330.0, 350.0]], over=(CASE, FACE))).selected
    assert set(result.domain.axes) == {CASE, CELL}
    expected = np.array([[300.0, 320.0, 300.0], [310.0, 330.0, 310.0]])
    np.testing.assert_allclose(result.values, expected if result.domain == domain(CASE, CELL) else expected.T)


def test_mapping_dependencies_are_coordinate_specific() -> None:
    expression = tensor_symbol_expr("temperature").sel(FACE, UPSTREAM)
    semantics = describe_expression(expression.tree, {"temperature": domain(FACE)})
    with EvaluationContext() as evaluation:
        evaluation.domains.bind(coordinate_axis(FACE, ("inlet", "middle", "outlet")))
        evaluation.domains.bind(coordinate_axis(CELL, ("first", "second", "third")))
        assert semantics.domain == domain(CELL)
        assert tuple(semantics.dependencies((2,), evaluation.domains)) == (SymbolCoordinate("temperature", (0,)),)
