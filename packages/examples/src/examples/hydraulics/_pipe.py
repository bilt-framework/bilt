"""Pipe with a fixed friction factor, its head loss given by the Darcy-Weisbach equation.

Sign convention: `flow` enters at the `inlet`, runs through the pipe and leaves at the
`outlet`. `head_loss` is the head at the inlet minus the head at the outlet. Both are
signed: water running from outlet to inlet has negative flow and negative head loss.
"""

import math
from typing import Annotated

from bilt_proposals import field

from bilt import Implementation, Interface, Quantity, equation, system
from bilt.units import meter, second
from bilt.units.dimensions import DIMENSIONLESS, LENGTH, TIME, VOLUME
from examples.hydraulics._hydraulic_port import HydraulicPort

STANDARD_GRAVITY = 9.80665 * meter / second**2


@system
class Pipe(metaclass=Interface):
    """A straight pipe of given length and diameter, following the inlet-to-outlet sign convention."""

    inlet: HydraulicPort = field()
    outlet: HydraulicPort = field()
    head_loss: Annotated[Quantity, LENGTH] = field()
    flow: Annotated[Quantity, VOLUME / TIME] = field()
    length: Annotated[Quantity, LENGTH] = field()
    diameter: Annotated[Quantity, LENGTH] = field()
    friction_factor: Annotated[Quantity, DIMENSIONLESS] = field()


@equation
def head_loss_is_head_difference(
    inlet: HydraulicPort, outlet: HydraulicPort, head_loss: Annotated[Quantity, LENGTH]
) -> bool:
    """Head lost along the pipe."""
    return head_loss == inlet.head - outlet.head


@equation
def flow_is_conserved(inlet: HydraulicPort, outlet: HydraulicPort) -> bool:
    """Water entering at the inlet leaves at the outlet."""
    return inlet.flow == -outlet.flow


@equation
def flow_enters_at_inlet(inlet: HydraulicPort, flow: Annotated[Quantity, VOLUME / TIME]) -> bool:
    """Flow through the pipe is the flow entering at the inlet."""
    return flow == inlet.flow


@equation
def head_loss_follows_darcy_weisbach(
    head_loss: Annotated[Quantity, LENGTH],
    flow: Annotated[Quantity, VOLUME / TIME],
    length: Annotated[Quantity, LENGTH],
    diameter: Annotated[Quantity, LENGTH],
    friction_factor: Annotated[Quantity, DIMENSIONLESS],
) -> bool:
    """Darcy-Weisbach, h = r Q |Q| with r = 8 f L / (g pi^2 D^5), signed with the flow."""
    resistance = 8.0 * friction_factor * length / (STANDARD_GRAVITY * math.pi**2 * diameter**5)
    # ty 0.0.100 rejects `abs` on a protocol whose `__abs__` returns `Self` (see TODO.md, small fixes).
    return head_loss == resistance * flow * abs(flow)  # ty: ignore[invalid-argument-type]


darcy_weisbach_pipe = Implementation(
    Pipe,
    [head_loss_is_head_difference, flow_is_conserved, flow_enters_at_inlet, head_loss_follows_darcy_weisbach],
)
