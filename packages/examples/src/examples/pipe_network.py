"""Three-cell pipe heat-transfer model with coordinate connectivity."""

import typing

from bilt import Implementation, Interface, Tensor, axis, domain, equation, field, system, tensor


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
def cell_physics(temperature_in: CellValues, temperature_out: OutValues, wall: OutValues, eta: float) -> bool:
    return temperature_out == temperature_in.sel(CELL, IDENTITY) + eta * (wall - temperature_in.sel(CELL, IDENTITY))


@equation
def heat_transfer(
    heat: CellValues, temperature_in: CellValues, wall: OutValues, eta: float, capacity_rate: float
) -> bool:
    return heat == capacity_rate * eta * (wall.sel(OUT, tensor(CELL_LABELS, over=CELL)) - temperature_in)


@equation
def outlet_boundary(outlet: float, inlet: float, heat: CellValues, capacity_rate: float) -> bool:
    return outlet == inlet + heat.sum(CELL) / capacity_rate


pipe_implementation = Implementation(Pipe, [connectivity, cell_physics, heat_transfer, outlet_boundary])
