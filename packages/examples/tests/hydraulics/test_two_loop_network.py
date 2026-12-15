"""Two-loop pipe network: forward solve from head or flow guesses, and an inverse solve.

Data (PROBLEMS.md, problem 2): reservoir head 50 m at A; demands 0.03, 0.04 and
0.03 m^3/s at B, C and D; friction factor 0.02 in every pipe; lengths and diameters

    pipe   length   diameter
    ab     500 m    0.30 m
    bc     400 m    0.20 m
    cd     500 m    0.20 m
    ad     400 m    0.25 m
    ac     600 m    0.20 m

The equations are nonlinear and have no closed-form solution, so the reference is a
numerical one (`reference_solutions.pipe_network` in the prototypes, SciPy's `fsolve`
to a residual below 1e-9), compared at ten significant figures:

    flow   ab 0.04413020989   bc 0.01413020989   cd -0.007246598147
           ad 0.03724659815   ac 0.01862319196   (m^3/s)
    head   B 49.33757719      C 48.92499849      D 49.06063854      (m)

Some results are exact whatever the solver:

- The reservoir supplies exactly the total demand, 0.10 m^3/s.
- `cd` flows from D to C, against its naming, so its flow is negative.
- Only differences of head enter the equations, so every flow is independent of the
  reservoir's head, and changing it moves every head by the same amount. Holding C at
  48 m therefore needs a reservoir head of 48 m + (50 - 48.92499849) m = 49.07500151 m.

The solution is unique (it minimizes the network's convex energy), so any guess that
converges reaches it. Guesses are needed only because Q |Q| has zero slope at zero
flow, where Newton's method stalls.

`examples.hydraulics` uses proposed APIs, so importing it raises
`ProposalNotImplementedError`. Each test imports it locally, so that the error marks
that test as an expected failure instead of stopping collection.
"""

import pytest
from bilt_proposals import ContinuousUnknown, ProposalNotImplementedError

from bilt.units import UNITLESS, meter, second

CUBIC_METERS_PER_SECOND = meter**3 / second
FRICTION_FACTOR = 0.02 * UNITLESS
REFERENCE_FLOWS = {
    "ab": 0.04413020989,
    "bc": 0.01413020989,
    "cd": -0.007246598147,
    "ad": 0.03724659815,
    "ac": 0.01862319196,
}


@pytest.mark.xfail(
    raises=ProposalNotImplementedError,
    reason="connectors, choosing implementations inside systems and ContinuousUnknown are proposed",
)
def test_solves_from_guesses_of_head() -> None:
    from examples.hydraulics import (  # noqa: PLC0415
        Demand,
        Pipe,
        Reservoir,
        TwoLoopNetwork,
        darcy_weisbach_pipe,
        fixed_demand,
        fixed_head_reservoir,
        hardy_cross_network,
    )

    network = TwoLoopNetwork(
        reservoir=Reservoir(head=50.0 * meter),
        demand_b=Demand(flow=0.03 * CUBIC_METERS_PER_SECOND, head=ContinuousUnknown(guess=45.0 * meter)),
        demand_c=Demand(flow=0.04 * CUBIC_METERS_PER_SECOND, head=ContinuousUnknown(guess=40.0 * meter)),
        demand_d=Demand(flow=0.03 * CUBIC_METERS_PER_SECOND, head=ContinuousUnknown(guess=40.0 * meter)),
        ab=Pipe(length=500.0 * meter, diameter=0.30 * meter, friction_factor=FRICTION_FACTOR),
        bc=Pipe(length=400.0 * meter, diameter=0.20 * meter, friction_factor=FRICTION_FACTOR),
        cd=Pipe(length=500.0 * meter, diameter=0.20 * meter, friction_factor=FRICTION_FACTOR),
        ad=Pipe(length=400.0 * meter, diameter=0.25 * meter, friction_factor=FRICTION_FACTOR),
        ac=Pipe(length=600.0 * meter, diameter=0.20 * meter, friction_factor=FRICTION_FACTOR),
    )

    with hardy_cross_network, darcy_weisbach_pipe, fixed_head_reservoir, fixed_demand:
        assert network.demand_b.head.convert_to(meter).value == pytest.approx(49.33757719, rel=1e-9)
        assert network.demand_c.head.convert_to(meter).value == pytest.approx(48.92499849, rel=1e-9)
        assert network.demand_d.head.convert_to(meter).value == pytest.approx(49.06063854, rel=1e-9)
        for name, flow in REFERENCE_FLOWS.items():
            pipe = getattr(network, name)
            assert pipe.flow.convert_to(CUBIC_METERS_PER_SECOND).value == pytest.approx(flow, rel=1e-9)
        assert network.reservoir.port.flow.convert_to(CUBIC_METERS_PER_SECOND).value == pytest.approx(-0.10)


@pytest.mark.xfail(
    raises=ProposalNotImplementedError,
    reason="connectors, choosing implementations inside systems and ContinuousUnknown are proposed",
)
def test_solves_from_guesses_of_flow() -> None:
    """Hardy Cross's own start: a guessed distribution of flow, here with `cd` the wrong way round."""
    from examples.hydraulics import (  # noqa: PLC0415
        Demand,
        Pipe,
        Reservoir,
        TwoLoopNetwork,
        darcy_weisbach_pipe,
        fixed_demand,
        fixed_head_reservoir,
        hardy_cross_network,
    )

    def pipe(length: float, diameter: float, guess: float) -> Pipe:
        return Pipe(
            length=length * meter,
            diameter=diameter * meter,
            friction_factor=FRICTION_FACTOR,
            flow=ContinuousUnknown(guess=guess * CUBIC_METERS_PER_SECOND),
        )

    network = TwoLoopNetwork(
        reservoir=Reservoir(head=50.0 * meter),
        demand_b=Demand(flow=0.03 * CUBIC_METERS_PER_SECOND),
        demand_c=Demand(flow=0.04 * CUBIC_METERS_PER_SECOND),
        demand_d=Demand(flow=0.03 * CUBIC_METERS_PER_SECOND),
        ab=pipe(500.0, 0.30, guess=0.04),
        bc=pipe(400.0, 0.20, guess=0.01),
        cd=pipe(500.0, 0.20, guess=0.01),
        ad=pipe(400.0, 0.25, guess=0.04),
        ac=pipe(600.0, 0.20, guess=0.02),
    )

    with hardy_cross_network, darcy_weisbach_pipe, fixed_head_reservoir, fixed_demand:
        for name, flow in REFERENCE_FLOWS.items():
            pipe_ = getattr(network, name)
            assert pipe_.flow.convert_to(CUBIC_METERS_PER_SECOND).value == pytest.approx(flow, rel=1e-9)
        assert network.demand_c.head.convert_to(meter).value == pytest.approx(48.92499849, rel=1e-9)


@pytest.mark.xfail(
    raises=ProposalNotImplementedError,
    reason="connectors, choosing implementations inside systems and ContinuousUnknown are proposed",
)
def test_finds_the_reservoir_head_that_holds_a_node_at_a_given_head() -> None:
    """The same model, solved the other way: C's head is given and the reservoir's is found."""
    from examples.hydraulics import (  # noqa: PLC0415
        Demand,
        Pipe,
        Reservoir,
        TwoLoopNetwork,
        darcy_weisbach_pipe,
        fixed_demand,
        fixed_head_reservoir,
        hardy_cross_network,
    )

    network = TwoLoopNetwork(
        reservoir=Reservoir(),
        demand_b=Demand(flow=0.03 * CUBIC_METERS_PER_SECOND, head=ContinuousUnknown(guess=45.0 * meter)),
        demand_c=Demand(flow=0.04 * CUBIC_METERS_PER_SECOND, head=48.0 * meter),
        demand_d=Demand(flow=0.03 * CUBIC_METERS_PER_SECOND, head=ContinuousUnknown(guess=45.0 * meter)),
        ab=Pipe(length=500.0 * meter, diameter=0.30 * meter, friction_factor=FRICTION_FACTOR),
        bc=Pipe(length=400.0 * meter, diameter=0.20 * meter, friction_factor=FRICTION_FACTOR),
        cd=Pipe(length=500.0 * meter, diameter=0.20 * meter, friction_factor=FRICTION_FACTOR),
        ad=Pipe(length=400.0 * meter, diameter=0.25 * meter, friction_factor=FRICTION_FACTOR),
        ac=Pipe(length=600.0 * meter, diameter=0.20 * meter, friction_factor=FRICTION_FACTOR),
    )

    with hardy_cross_network, darcy_weisbach_pipe, fixed_head_reservoir, fixed_demand:
        assert network.reservoir.head.convert_to(meter).value == pytest.approx(49.07500151, rel=1e-9)
        assert network.cd.flow.convert_to(CUBIC_METERS_PER_SECOND).value == pytest.approx(
            REFERENCE_FLOWS["cd"], rel=1e-9
        )
