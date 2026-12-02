"""Reservoir: holds the junction it is connected to at a fixed head.

Its port flow is left free: it supplies whatever the network draws, so its flow is
negative (out of the reservoir, into the network).
"""

from typing import Annotated

from bilt_proposals import field

from bilt import Implementation, Interface, Quantity, system
from bilt.units.dimensions import LENGTH
from examples.hydraulics._hydraulic_port import HydraulicPort, head_is_port_head


@system
class Reservoir(metaclass=Interface):
    """A single port held at the reservoir's head."""

    port: HydraulicPort = field()
    head: Annotated[Quantity, LENGTH] = field()


fixed_head_reservoir = Implementation(Reservoir, [head_is_port_head])
