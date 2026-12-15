"""Hydraulic port: the group of ports a component shares with whatever it is connected to."""

from typing import Annotated

from bilt_proposals import field

from bilt import Interface, Quantity, equation, system
from bilt.units.dimensions import LENGTH, TIME, VOLUME


@system
class HydraulicPort(metaclass=Interface):
    """Head is shared at a junction; flow, positive into the component, sums to zero."""

    head: Annotated[Quantity, LENGTH] = field()
    flow: Annotated[Quantity, VOLUME / TIME] = field(flow=True)


@equation
def head_is_port_head(port: HydraulicPort, head: Annotated[Quantity, LENGTH]) -> bool:
    """`head` is the head at the component's one port: the head of the node it is connected to."""
    return head == port.head
