"""Engineering models expressed with ordinary tensor equations."""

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

if typing.TYPE_CHECKING:
    from bilt._backend import Backend

CELL = axis("cell")
OUT = axis("out_cell")
CELL_LABELS = ("first", "middle", "last")
PREDECESSOR = tensor(["first", "first", "middle"], over=CELL)
IDENTITY = tensor(CELL_LABELS, over=OUT)
CellValues = typing.Annotated[Tensor, domain(CELL)]
OutValues = typing.Annotated[Tensor, domain(OUT)]


@system
class Pipe(metaclass=Interface):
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


class PipeBoundaries(typing.TypedDict, total=False):
    inlet: float
    outlet: float


@pytest.mark.parametrize("backend", (PYTHON_BACKEND, JAX_BACKEND), ids=("python", "jax"))
@pytest.mark.parametrize("reverse", (False, True), ids=("forward", "inverse"))
def test_native_pipe(backend: Backend, reverse: bool) -> None:
    """The boundary mask is explicit; no dense connectivity matrices are supplied."""
    with (
        EvaluationContext() as evaluation,
        backend,
        Implementation(Pipe, [connectivity, cell_physics, heat_transfer, outlet_boundary]),
    ):
        evaluation.domains.bind(coordinate_axis(CELL, CELL_LABELS))
        evaluation.domains.bind(coordinate_axis(OUT, CELL_LABELS))
        boundaries: PipeBoundaries = {"outlet": 348.8} if reverse else {"inlet": 300.0}
        result = Pipe(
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
        assert np.sum(result.heat.values) == pytest.approx(100.0 * (result.outlet - result.inlet), rel=1e-5)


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
        current = result.current
        assert current.coordinate_axes == (coordinate_axis(BRANCH, ("R1", "R2", "R3", "R4", "R5")),)
        branch_current = dict(zip(current.coordinate_axes[0].coordinates, current.values.tolist(), strict=True))
        assert branch_current == pytest.approx({"R1": 2.0, "R2": 2.0, "R3": 3.0, "R4": 1.0, "R5": 2.0})

        # Independent Kirchhoff current balance: outgoing minus incoming.
        # Replace with grouped sum in the model once that operation is supported.
        injection = {
            "supply": branch_current["R1"] + branch_current["R2"],
            "left": branch_current["R3"] + branch_current["R5"] - branch_current["R1"],
            "right": branch_current["R4"] - branch_current["R2"] - branch_current["R5"],
            "ground": -branch_current["R3"] - branch_current["R4"],
        }
        assert injection == pytest.approx({"supply": 4.0, "left": 3.0, "right": -3.0, "ground": -4.0})
        assert sum(injection.values()) == pytest.approx(0.0)


SPECIES = axis("species")
REACTION = axis("reaction")


@system
class Chemistry(metaclass=Interface):
    coefficients: Tensor = field()
    extent: Tensor = field()
    changes: Tensor = field()


@equation
def species_balance(changes: Tensor, coefficients: Tensor, extent: Tensor) -> bool:
    return changes == (coefficients * extent).sum(REACTION)


def test_weighted_chemistry_contraction() -> None:
    with Implementation(Chemistry, [species_balance]):
        result = Chemistry(
            coefficients=tensor([[-2.0], [2.0], [1.0]], over=(SPECIES, REACTION)),
            extent=tensor([5.0], over=REACTION),
        )
        np.testing.assert_allclose(result.changes.values, [-10.0, 10.0, 5.0])
        np.testing.assert_allclose(np.array([[2.0, 2.0, 0.0], [1.0, 0.0, 2.0]]) @ result.changes.values, [0.0, 0.0])
