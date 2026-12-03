"""Native coordinate selection uses compact structural metadata, not matrices."""

import typing

import numpy as np
import pytest

from bilt import (
    JAX_BACKEND,
    PYTHON_BACKEND,
    CoordinateMap,
    Implementation,
    Interface,
    Tensor,
    axis,
    coordinate_axis,
    domain,
    equation,
    field,
    system,
    tensor,
)
from bilt.core._evaluation_context import EvaluationContext
from bilt.symbolic._expressions import tensor_symbol_expr
from bilt.symbolic._operator_semantics import SymbolCoordinate, describe_expression

if typing.TYPE_CHECKING:
    from bilt._backend import Backend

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
    expression = tensor_symbol_expr("temperature").sel(FACE, UPSTREAM)
    semantics = describe_expression(expression.tree, {"temperature": domain(FACE)})
    with EvaluationContext() as evaluation:
        evaluation.domains.bind(coordinate_axis(FACE, ("inlet", "middle", "outlet")))
        evaluation.domains.bind(coordinate_axis(CELL, ("first", "second", "third")))
        assert semantics.domain == domain(CELL)
        assert tuple(semantics.dependencies((2,), evaluation.domains)) == (SymbolCoordinate("temperature", (0,)),)


OUT = axis("out_cell")
CELL_LABELS = ("first", "middle", "last")
PREDECESSOR = CoordinateMap(CELL, ("first", "first", "middle"))
IDENTITY = CoordinateMap(OUT, CELL_LABELS)
CellValues = typing.Annotated[Tensor, domain(CELL)]
OutValues = typing.Annotated[Tensor, domain(OUT)]


@system
class NativePipe(metaclass=Interface):
    temperature_in: Tensor = field()
    temperature_out: Tensor = field()
    wall: Tensor = field()
    eta: float = field()
    interior: Tensor = field()
    boundary: Tensor = field()
    inlet: float = field()
    outlet: float = field()
    heat: Tensor = field()
    capacity_rate: float = field()


@equation
def connectivity(
    temperature_in: CellValues,
    temperature_out: OutValues,
    interior: CellValues,
    boundary: CellValues,
    inlet: float,
) -> bool:
    return temperature_in == interior * temperature_out.sel(OUT, PREDECESSOR) + boundary * inlet


@equation
def cell_physics(temperature_in: CellValues, temperature_out: OutValues, wall: CellValues, eta: float) -> bool:
    return temperature_out == (temperature_in + eta * (wall - temperature_in)).sel(CELL, IDENTITY)


@equation
def heat_transfer(
    heat: CellValues, temperature_in: CellValues, wall: CellValues, eta: float, capacity_rate: float
) -> bool:
    return heat == capacity_rate * eta * (wall - temperature_in)


@equation
def outlet_boundary(outlet: float, temperature_out: OutValues) -> bool:
    return outlet == temperature_out.isel(OUT, -1)


@pytest.mark.parametrize("backend", (PYTHON_BACKEND, JAX_BACKEND), ids=("python", "jax"))
@pytest.mark.parametrize("reverse", (False, True), ids=("forward", "inverse"))
def test_native_pipe(backend: Backend, reverse: bool) -> None:
    """The boundary mask is explicit; no dense connectivity matrices are supplied."""
    with (
        EvaluationContext() as evaluation,
        backend,
        Implementation(NativePipe, [connectivity, cell_physics, heat_transfer, outlet_boundary]),
    ):
        evaluation.domains.bind(coordinate_axis(CELL, CELL_LABELS))
        evaluation.domains.bind(coordinate_axis(OUT, CELL_LABELS))
        boundaries = {"outlet": 348.8} if reverse else {"inlet": 300.0}
        result = NativePipe(
            **boundaries,
            wall=tensor([400.0, 400.0, 400.0], over=CELL),
            interior=tensor([0.0, 1.0, 1.0], over=CELL),
            boundary=tensor([1.0, 0.0, 0.0], over=CELL),
            eta=0.2,
            capacity_rate=100.0,
        )
        np.testing.assert_allclose(result.temperature_in.values, [300.0, 320.0, 336.0], rtol=1e-5)
        np.testing.assert_allclose(result.temperature_out.values, [320.0, 336.0, 348.8], rtol=1e-5)
        np.testing.assert_allclose(result.heat.values, [2000.0, 1600.0, 1280.0], rtol=1e-5)
        assert result.inlet == pytest.approx(300.0, rel=1e-5)
        assert result.outlet == pytest.approx(348.8, rel=1e-5)
