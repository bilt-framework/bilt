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
UPSTREAM = tensor(["inlet", "middle", "inlet"], over=CELL)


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
PREDECESSOR = tensor(["first", "first", "middle"], over=CELL)
IDENTITY = tensor(CELL_LABELS, over=OUT)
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


def test_large_selector_has_linear_storage() -> None:
    size = 10_000
    selector = tensor(np.arange(size - 1), over=CELL)
    expression = tensor_symbol_expr("temperature").sel(FACE, selector)
    semantics = describe_expression(expression.tree, {"temperature": domain(FACE)})
    with EvaluationContext() as evaluation:
        evaluation.domains.bind(coordinate_axis(FACE, range(size)))
        evaluation.domains.bind(coordinate_axis(CELL, range(size - 1)))
        assert tuple(semantics.dependencies((size - 2,), evaluation.domains)) == (
            SymbolCoordinate("temperature", (size - 2,)),
        )


NODE = axis("node")
BRANCH = axis("branch")
START = tensor({"R1": "supply", "R2": "supply", "R3": "left", "R4": "right", "R5": "left"}, over=BRANCH)
END = tensor({"R5": "right", "R4": "ground", "R3": "ground", "R2": "right", "R1": "left"}, over=BRANCH)


@system
class Network(metaclass=Interface):
    potential: Tensor = field()
    voltage: Tensor = field()
    resistance: Tensor = field()
    current: Tensor = field()


@equation
def network_voltage(potential: Tensor, voltage: Tensor) -> bool:
    return voltage == potential.sel(NODE, START) - potential.sel(NODE, END)


@equation
def network_current(voltage: Tensor, resistance: Tensor, current: Tensor) -> bool:
    return voltage == resistance * current


@pytest.mark.parametrize("backend", (PYTHON_BACKEND, JAX_BACKEND), ids=("python", "jax"))
def test_native_arbitrary_network(backend: Backend) -> None:
    with backend, Implementation(Network, [network_voltage, network_current]):
        result = Network(
            potential=tensor({"supply": 10.0, "left": 6.0, "right": 4.0, "ground": 0.0}, over=NODE),
            resistance=tensor({"R1": 2.0, "R2": 3.0, "R3": 2.0, "R4": 4.0, "R5": 1.0}, over=BRANCH),
        )
        np.testing.assert_allclose(result.current.values, [2.0, 2.0, 3.0, 1.0, 2.0])
        assert result.current.coordinate_axes == (coordinate_axis(BRANCH, ("R1", "R2", "R3", "R4", "R5")),)
