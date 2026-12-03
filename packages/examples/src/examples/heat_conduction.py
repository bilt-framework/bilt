"""Steady one-dimensional finite-volume heat conduction with internal heating."""

import typing

from bilt import Implementation, Interface, Tensor, axis, domain, equation, field, system, tensor

NODE = axis("thermal_node")
FACE = axis("thermal_face")
NodeValues = typing.Annotated[Tensor, domain(NODE)]
FaceValues = typing.Annotated[Tensor, domain(FACE)]

START = tensor({"left_face": "left", "middle_face": "first", "right_face": "second"}, over=FACE)
END = tensor({"left_face": "first", "middle_face": "second", "right_face": "right"}, over=FACE)


@system
class HeatConduction(metaclass=Interface):
    """A rod discretised into nodes connected by thermal conductances."""

    temperature: Tensor = field()
    conductance: Tensor = field()
    heat_flux: Tensor = field()
    net_outflow: Tensor = field()
    source: Tensor = field()
    fixed: Tensor = field()
    free: Tensor = field()
    boundary_temperature: Tensor = field()


@equation
def fourier_law(heat_flux: FaceValues, temperature: NodeValues, conductance: FaceValues) -> bool:
    """Compute heat flow from warmer to colder nodes."""
    return heat_flux == conductance * (temperature.sel(NODE, START) - temperature.sel(NODE, END))


@equation
def net_heat(net_outflow: NodeValues, heat_flux: FaceValues) -> bool:
    """Accumulate signed heat flow at each node."""
    return net_outflow == heat_flux.sum(FACE, group_by=START, into=NODE) - heat_flux.sum(FACE, group_by=END, into=NODE)


@equation
def thermal_boundary(  # noqa: PLR0913, PLR0917
    temperature: NodeValues,
    net_outflow: NodeValues,
    source: NodeValues,
    fixed: NodeValues,
    free: NodeValues,
    boundary_temperature: NodeValues,
) -> bool:
    """Fix terminal temperatures and balance heat at interior nodes."""
    return fixed * (temperature - boundary_temperature) + free * (net_outflow - source) == 0.0


conduction_implementation = Implementation(HeatConduction, [fourier_law, net_heat, thermal_boundary])
