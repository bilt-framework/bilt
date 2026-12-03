"""Test-only connectivity prototype: ordinary equations and coordinate maps.

No new public API or numerical solver. Dense lowering is a reference, not
the proposed scalable implementation.
"""

import dataclasses
import typing

import numpy as np
import pytest

from bilt import (
    CoordinateAxis,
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

if typing.TYPE_CHECKING:
    from bilt.symbolic._axes import Coordinate


@dataclasses.dataclass(frozen=True, slots=True)
class CoordinateMap:
    source: CoordinateAxis
    target: CoordinateAxis
    references: tuple[Coordinate | None, ...]

    def __post_init__(self) -> None:
        if self.source.axis == self.target.axis:
            msg = "Reference and result axes must be distinct in dense lowering."
            raise ValueError(msg)
        if len(set(self.source.coordinates)) != len(self.source) or len(set(self.target.coordinates)) != len(self.target):
            msg = "Coordinate labels must be unique."
            raise ValueError(msg)
        if len(self.references) != len(self.target):
            msg = "Expected one reference per target coordinate."
            raise ValueError(msg)
        if set(self.references) - {None, *self.source.coordinates}:
            msg = "Reference is absent from the source axis."
            raise ValueError(msg)

    @classmethod
    def offset(cls, source: CoordinateAxis, target: CoordinateAxis, offset: int) -> CoordinateMap:
        if len(source) != len(target):
            msg = "Offset requires equally sized axes."
            raise ValueError(msg)
        return cls(
            source,
            target,
            tuple(
                source.coordinates[index + offset] if 0 <= index + offset < len(source) else None
                for index in range(len(target))
            ),
        )

    def coefficients(self) -> Tensor:
        """Reference implementation of gather and its transpose via contractions."""
        positions = {coordinate: index for index, coordinate in enumerate(self.source.coordinates)}
        values = np.zeros((len(self.target), len(self.source)))
        for index, reference in enumerate(self.references):
            if reference is not None:
                values[index, positions[reference]] = 1.0
        return tensor(values, over=(self.target.axis, self.source.axis))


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
    temperature_in: CellValues, temperature_out: OutValues, predecessor: MapValues, boundary_mask: CellValues, inlet: float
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
    cells = coordinate_axis(CELL, ("first", "middle", "last"))
    outlets = coordinate_axis(OUT, cells.coordinates)
    predecessor = CoordinateMap.offset(outlets, cells, -1)
    identity = CoordinateMap.offset(outlets, cells, 0)

    with Implementation(Pipe, [pipe_connectivity, pipe_physics, pipe_heat, pipe_outlet]):
        result = Pipe(
            predecessor=predecessor.coefficients(),
            identity=identity.coefficients(),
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


def test_offset_topology_without_dense_materialisation() -> None:
    cells = coordinate_axis(CELL, range(10_000))
    outlets = coordinate_axis(OUT, range(10_000))
    mapping = CoordinateMap.offset(outlets, cells, -1)
    assert mapping.references[0] is None
    assert mapping.references[-1] == len(cells) - 2
    assert len(mapping.references) == len(cells)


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
    nodes = coordinate_axis(NODE, ("supply", "left", "right", "ground"))
    branches = coordinate_axis(BRANCH, ("upper_left", "upper_right", "lower_left", "lower_right", "bridge"))
    start = CoordinateMap(nodes, branches, ("supply", "supply", "left", "right", "left"))
    end = CoordinateMap(nodes, branches, ("left", "right", "ground", "ground", "right"))

    with Implementation(Circuit, [voltage_drop, ohms_law, junction_balance]):
        result = Circuit(
            start=start.coefficients(),
            end=end.coefficients(),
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
