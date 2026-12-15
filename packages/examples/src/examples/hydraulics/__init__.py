"""A minimal hydraulics library and the pipe networks built from it.

Written against proposed APIs (`bilt_proposals`): importing this package raises
`ProposalNotImplementedError` until connectors exist in Bilt.
"""

from examples.hydraulics._demand import Demand, fixed_demand
from examples.hydraulics._hydraulic_port import HydraulicPort
from examples.hydraulics._pipe import Pipe, darcy_weisbach_pipe
from examples.hydraulics._reservoir import Reservoir, fixed_head_reservoir
from examples.hydraulics._two_loop_network import TwoLoopNetwork, hardy_cross_network

__all__ = [
    "Demand",
    "HydraulicPort",
    "Pipe",
    "Reservoir",
    "TwoLoopNetwork",
    "darcy_weisbach_pipe",
    "fixed_demand",
    "fixed_head_reservoir",
    "hardy_cross_network",
]
