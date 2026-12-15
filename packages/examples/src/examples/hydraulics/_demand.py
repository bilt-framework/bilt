"""Demand: water drawn from the junction it is connected to, such as a town's consumption."""

from typing import Annotated

from bilt_proposals import field

from bilt import Implementation, Interface, Quantity, equation, system
from bilt.units.dimensions import LENGTH, TIME, VOLUME
from examples.hydraulics._hydraulic_port import HydraulicPort, head_is_port_head


@system
class Demand(metaclass=Interface):
    """A single port drawing `flow` out of the network, at the junction's `head`."""

    port: HydraulicPort = field()
    flow: Annotated[Quantity, VOLUME / TIME] = field()
    head: Annotated[Quantity, LENGTH] = field()


@equation
def flow_is_drawn_at_port(port: HydraulicPort, flow: Annotated[Quantity, VOLUME / TIME]) -> bool:
    """The demand draws `flow` into itself through its port."""
    return port.flow == flow


fixed_demand = Implementation(Demand, [flow_is_drawn_at_port, head_is_port_head])
