r"""Two-loop pipe network in the style of Hardy Cross.

Water enters at A from a reservoir and is drawn off at B, C and D. Each pipe is named
for its nodes, and its flow is positive from the first to the second (`ab`: A -> B).

        A ---ab--- B
        | \        |
       ad   ac    bc
        |      \   |
        D ---cd--- C

The network is by definition these pipes, a reservoir and three demands, so they are
fields, and the implementation is only the topology: one `Connection` per node.
"""

from bilt_proposals import Connection, equation, field

from bilt import Implementation, Interface, system
from examples.hydraulics._demand import Demand
from examples.hydraulics._hydraulic_port import HydraulicPort
from examples.hydraulics._pipe import Pipe
from examples.hydraulics._reservoir import Reservoir


@system
class TwoLoopNetwork(metaclass=Interface):
    """Five pipes in two loops, fed at A and drawn from at B, C and D."""

    reservoir: Reservoir = field()
    demand_b: Demand = field()
    demand_c: Demand = field()
    demand_d: Demand = field()
    ab: Pipe = field()
    bc: Pipe = field()
    cd: Pipe = field()
    ad: Pipe = field()
    ac: Pipe = field()


@equation
def node_a(reservoir: Reservoir, ab: Pipe, ad: Pipe, ac: Pipe) -> Connection[HydraulicPort]:
    """Node A: the reservoir, and the inlets of ab, ad and ac."""
    return Connection(reservoir.port, ab.inlet, ad.inlet, ac.inlet)


@equation
def node_b(demand_b: Demand, ab: Pipe, bc: Pipe) -> Connection[HydraulicPort]:
    """Node B: demand B, ab's outlet and bc's inlet."""
    return Connection(demand_b.port, ab.outlet, bc.inlet)


@equation
def node_c(demand_c: Demand, bc: Pipe, ac: Pipe, cd: Pipe) -> Connection[HydraulicPort]:
    """Node C: demand C, the outlets of bc and ac, and cd's inlet."""
    return Connection(demand_c.port, bc.outlet, ac.outlet, cd.inlet)


@equation
def node_d(demand_d: Demand, cd: Pipe, ad: Pipe) -> Connection[HydraulicPort]:
    """Node D: demand D and the outlets of cd and ad."""
    return Connection(demand_d.port, cd.outlet, ad.outlet)


hardy_cross_network = Implementation(TwoLoopNetwork, [node_a, node_b, node_c, node_d])
