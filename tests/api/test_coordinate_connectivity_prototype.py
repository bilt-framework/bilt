"""Independent dense references for connectivity equations.

No new public API or numerical solver. Dense lowering is a reference, not
the proposed scalable implementation.
"""

import typing

import numpy as np
import pytest

from bilt import (
    Implementation,
    Interface,
    Tensor,
    axis,
    domain,
    equation,
    field,
    system,
    tensor,
)

CELL = axis("cell")
OUT = axis("out_cell")
CellValues = typing.Annotated[Tensor, domain(CELL)]
OutValues = typing.Annotated[Tensor, domain(OUT)]
MapValues = typing.Annotated[Tensor, domain(CELL, OUT)]


@system
class Pipe(metaclass=Interface):
    temperature_in: Tensor = field()
    temperature_out: Tensor = field()
    wall: Tensor = field()
    eta: float = field()
    capacity_rate: float = field()
    heat: Tensor = field()
    predecessor: Tensor = field()
    identity: Tensor = field()
    boundary_mask: Tensor = field()
    inlet: float = field()
    outlet: float = field()


@equation
def pipe_connectivity(
    temperature_in: CellValues,
    temperature_out: OutValues,
    predecessor: MapValues,
    boundary_mask: CellValues,
    inlet: float,
) -> bool:
    return temperature_in == (predecessor * temperature_out).sum(OUT) + boundary_mask * inlet


@equation
def pipe_physics(
    temperature_in: CellValues, temperature_out: OutValues, identity: MapValues, wall: CellValues, eta: float
) -> bool:
    return temperature_out == (identity * (temperature_in + eta * (wall - temperature_in))).sum(CELL)


@equation
def pipe_heat(heat: CellValues, temperature_in: CellValues, wall: CellValues, eta: float, capacity_rate: float) -> bool:
    return heat == capacity_rate * eta * (wall - temperature_in)


@equation
def pipe_outlet(outlet: float, temperature_out: OutValues) -> bool:
    return outlet == temperature_out.isel(OUT, -1)


def test_pipe_coordinate_maps() -> None:
    with Implementation(Pipe, [pipe_connectivity, pipe_physics, pipe_heat, pipe_outlet]):
        result = Pipe(
            predecessor=tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], over=(CELL, OUT)),
            identity=tensor(np.eye(3), over=(CELL, OUT)),
            boundary_mask=tensor([1.0, 0.0, 0.0], over=CELL),
            inlet=300.0,
            wall=tensor([400.0, 400.0, 400.0], over=CELL),
            eta=0.2,
            capacity_rate=100.0,
        )
        np.testing.assert_allclose(result.temperature_in.values, [300.0, 320.0, 336.0])
        np.testing.assert_allclose(result.temperature_out.values, [320.0, 336.0, 348.8])
        np.testing.assert_allclose(result.heat.values, [2000.0, 1600.0, 1280.0])
        assert result.outlet == pytest.approx(348.8)
        assert np.sum(result.heat.values) == pytest.approx(100.0 * (result.outlet - 300.0))


NODE = axis("node")
BRANCH = axis("branch")


@system
class Circuit(metaclass=Interface):
    start: Tensor = field()
    end: Tensor = field()
    potential: Tensor = field()
    resistance: Tensor = field()
    voltage: Tensor = field()
    current: Tensor = field()
    injection: Tensor = field()


@equation
def voltage_drop(voltage: Tensor, potential: Tensor, start: Tensor, end: Tensor) -> bool:
    return voltage == ((start - end) * potential).sum(NODE)


@equation
def ohms_law(voltage: Tensor, current: Tensor, resistance: Tensor) -> bool:
    return voltage == current * resistance


@equation
def junction_balance(injection: Tensor, current: Tensor, start: Tensor, end: Tensor) -> bool:
    return injection == ((start - end) * current).sum(BRANCH)


def test_arbitrary_circuit_coordinate_maps() -> None:
    with Implementation(Circuit, [voltage_drop, ohms_law, junction_balance]):
        result = Circuit(
            start=tensor(np.eye(4)[[0, 0, 1, 2, 1]], over=(BRANCH, NODE)),
            end=tensor(np.eye(4)[[1, 2, 3, 3, 2]], over=(BRANCH, NODE)),
            potential=tensor([10.0, 6.0, 4.0, 0.0], over=NODE),
            resistance=tensor([2.0, 3.0, 2.0, 4.0, 1.0], over=BRANCH),
        )
        np.testing.assert_allclose(result.current.values, [2.0, 2.0, 3.0, 1.0, 2.0])
        np.testing.assert_allclose(result.injection.values, [4.0, 3.0, -3.0, -4.0])
        assert np.sum(result.injection.values) == pytest.approx(0.0)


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
