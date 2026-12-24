"""Initial temperature rate on a periodic rectangular plate."""

from typing import Annotated

from bilt import (
    Implementation,
    Interface,
    Quantity,
    QuantityTensor,
    axis,
    coordinate_offset,
    equation,
    field,
    preview,
    system,
)
from bilt.units.dimensions import LENGTH, TEMPERATURE, TIME

X = axis("x")
Y = axis("y")
EAST = coordinate_offset(X, offset=1, boundary="periodic")
WEST = coordinate_offset(X, offset=-1, boundary="periodic")
NORTH = coordinate_offset(Y, offset=1, boundary="periodic")
SOUTH = coordinate_offset(Y, offset=-1, boundary="periodic")

TemperatureDifference = Annotated[QuantityTensor, TEMPERATURE]
Length = Annotated[Quantity, LENGTH]
Diffusivity = Annotated[Quantity, LENGTH**2 / TIME]
Rate = Annotated[QuantityTensor, TEMPERATURE / TIME]


@system
class HeatPlate(metaclass=Interface):
    """Diffusion of a temperature perturbation with constant thermal diffusivity."""

    temperature: TemperatureDifference = field()
    dx: Length = field()
    dy: Length = field()
    diffusivity: Diffusivity = field()
    rate: Rate = field()


with preview("coordinate_connectivity"):

    @equation
    def heat_equation(
        temperature: TemperatureDifference, dx: Length, dy: Length, diffusivity: Diffusivity, rate: Rate
    ) -> bool:
        """Apply a five-point Laplacian with independent spacings along x and y."""
        return rate == diffusivity * (
            (temperature.sel(X, EAST) - 2.0 * temperature + temperature.sel(X, WEST)) / dx**2
            + (temperature.sel(Y, NORTH) - 2.0 * temperature + temperature.sel(Y, SOUTH)) / dy**2
        )


plate = Implementation(HeatPlate, [heat_equation])
