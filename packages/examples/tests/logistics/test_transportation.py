r"""Hitchcock's transportation problem: evaluating a plan, and finding the cheapest.

Unit costs in GBP2025 per tonne, supply and demand in tonnes (PROBLEMS.md, problem 7):

    plant \ customer    1    2    3    4    supply
    1                   8    6   10    9    300
    2                   9   12   13    7    400
    3                  14    9   16    5    500
    demand            250  350  400  200

Expected values are exact, and proved optimal by linear programming duality. With a
potential u[p] for each plant and v[c] for each customer, a feasible plan is optimal if
every reduced cost unit_cost[p, c] - u[p] - v[c] is nonnegative, is zero on every route
the plan uses, and u[p] is zero for every plant with supply to spare (u[p] <= 0
otherwise); it is the unique optimum if the reduced cost of every unused route is
positive. The potentials u = (-3, 0, 0), v = (9, 9, 13, 5) give reduced costs

    plant \ customer    1    2    3    4
    1                   2    0    0    7
    2                   0    3    0    2
    3                   5    0    3    0

and prove both cases tested:

- **Balanced** (the data above). Supply and demand both total 1200 t, so every plant
  ships all it has. The unique optimum, using exactly the zero-cost routes, is

      plant 1:   0   50  250    0
      plant 2: 250    0  150    0
      plant 3:   0  300    0  200

  at a cost of sum v[c] demand[c] + sum u[p] supply[p] = 11600 - 3 x 300 = GBP 10,700.

- **Spare supply** (plant 1's supply raised to 400 t). Plant 2 now has 100 t to spare, so
  its supply constraint is inactive (u[2] = 0, as required). The unique optimum moves
  100 t of customer 3's order from plant 2 to plant 1:

      plant 1:   0   50  350    0
      plant 2: 250    0   50    0
      plant 3:   0  300    0  200

  at 11600 - 3 x 400 = GBP 10,400.

Bilt returns quantities in base units (tonnes as kilograms, GBP2025 as USD2025), so the
tests convert before comparing, and read a tensor's values in a stated order of
dimensions, since a result's axis order follows the evaluation's, not the model's.

`examples.logistics` uses proposed APIs (inequalities), so importing it raises
`ProposalNotImplementedError`. Each test imports it locally, so that the error marks that
test as an expected failure instead of stopping collection.
"""

import numpy as np
import pytest
from bilt_proposals import ContinuousUnknown, Minimize, ProposalNotImplementedError

from bilt import Dim, Quantity, QuantityTensor, dim, tensor
from bilt.errors import BiltEvaluationError, BiltInputDimensionalityError
from bilt.units import GBP, Unit, tonne

POUNDS = GBP[2025]
UNIT_COSTS = [[8.0, 6.0, 10.0, 9.0], [9.0, 12.0, 13.0, 7.0], [14.0, 9.0, 16.0, 5.0]]
SUPPLY = [300.0, 400.0, 500.0]
SPARE_SUPPLY = [400.0, 400.0, 500.0]
DEMAND = [250.0, 350.0, 400.0, 200.0]
OPTIMAL_PLAN = [[0.0, 50.0, 250.0, 0.0], [250.0, 0.0, 150.0, 0.0], [0.0, 300.0, 0.0, 200.0]]
OPTIMAL_PLAN_WITH_SPARE_SUPPLY = [[0.0, 50.0, 350.0, 0.0], [250.0, 0.0, 50.0, 0.0], [0.0, 300.0, 0.0, 200.0]]


def values_over(quantity: Quantity, unit: Unit, *dims: Dim) -> np.ndarray:
    """The values of a tensor `quantity` in `unit`, with its axes in the order of `dims`."""
    assert isinstance(quantity, QuantityTensor)
    converted = quantity.convert_to(unit)
    assert set(converted.domain.dims) == set(dims)
    return np.transpose(converted.values, [converted.domain.dims.index(d) for d in dims])


@pytest.mark.xfail(raises=ProposalNotImplementedError, reason="examples.logistics uses proposed APIs")
def test_evaluates_the_cost_of_a_plan() -> None:
    from examples.logistics import Transportation, customer, linear_transportation, plant  # noqa: PLC0415

    plan = Transportation(
        shipment=tensor(OPTIMAL_PLAN, over=(plant, customer), unit=tonne),
        unit_cost=tensor(UNIT_COSTS, over=(plant, customer), unit=POUNDS / tonne),
        supply=tensor(SUPPLY, over=plant, unit=tonne),
        demand=tensor(DEMAND, over=customer, unit=tonne),
    )

    with linear_transportation:
        assert plan.total_cost.convert_to(POUNDS).value == pytest.approx(10_700.0)
        np.testing.assert_allclose(values_over(plan.shipped_from, tonne, plant), SUPPLY)
        np.testing.assert_allclose(values_over(plan.delivered_to, tonne, customer), DEMAND)


@pytest.mark.xfail(
    raises=ProposalNotImplementedError, reason="inequalities, ContinuousUnknown and Minimize are proposed"
)
def test_finds_the_cheapest_plan() -> None:
    """The plan's domain comes from the model and its extents from the data: no guess needed."""
    from examples.logistics import Transportation, customer, linear_transportation, plant  # noqa: PLC0415

    problem = Transportation(
        shipment=ContinuousUnknown(),
        unit_cost=tensor(UNIT_COSTS, over=(plant, customer), unit=POUNDS / tonne),
        supply=tensor(SUPPLY, over=plant, unit=tonne),
        demand=tensor(DEMAND, over=customer, unit=tonne),
        total_cost=Minimize(),
    )

    with linear_transportation:
        assert problem.total_cost.convert_to(POUNDS).value == pytest.approx(10_700.0)
        np.testing.assert_allclose(values_over(problem.shipment, tonne, plant, customer), OPTIMAL_PLAN, atol=1e-9)


@pytest.mark.xfail(
    raises=ProposalNotImplementedError, reason="inequalities, ContinuousUnknown and Minimize are proposed"
)
def test_leaves_spare_supply_unshipped() -> None:
    """With more supply than demand, the supply inequality is inactive at plant 2."""
    from examples.logistics import Transportation, customer, linear_transportation, plant  # noqa: PLC0415

    problem = Transportation(
        shipment=ContinuousUnknown(),
        unit_cost=tensor(UNIT_COSTS, over=(plant, customer), unit=POUNDS / tonne),
        supply=tensor(SPARE_SUPPLY, over=plant, unit=tonne),
        demand=tensor(DEMAND, over=customer, unit=tonne),
        total_cost=Minimize(),
    )

    with linear_transportation:
        assert problem.total_cost.convert_to(POUNDS).value == pytest.approx(10_400.0)
        np.testing.assert_allclose(
            values_over(problem.shipment, tonne, plant, customer), OPTIMAL_PLAN_WITH_SPARE_SUPPLY, atol=1e-9
        )
        np.testing.assert_allclose(values_over(problem.shipped_from, tonne, plant), [400.0, 300.0, 500.0], atol=1e-9)


@pytest.mark.xfail(
    raises=ProposalNotImplementedError, reason="inequalities, ContinuousUnknown and Minimize are proposed"
)
def test_a_guess_does_not_change_the_optimum() -> None:
    """A guess is only a starting point: the optimum is unique, so it is found from anywhere."""
    from examples.logistics import Transportation, customer, linear_transportation, plant  # noqa: PLC0415

    problem = Transportation(
        shipment=ContinuousUnknown(guess=tensor(np.full((3, 4), 100.0), over=(plant, customer), unit=tonne)),
        unit_cost=tensor(UNIT_COSTS, over=(plant, customer), unit=POUNDS / tonne),
        supply=tensor(SUPPLY, over=plant, unit=tonne),
        demand=tensor(DEMAND, over=customer, unit=tonne),
        total_cost=Minimize(),
    )

    with linear_transportation:
        np.testing.assert_allclose(values_over(problem.shipment, tonne, plant, customer), OPTIMAL_PLAN, atol=1e-9)


@pytest.mark.xfail(raises=ProposalNotImplementedError, reason="ContinuousUnknown is proposed")
def test_a_guess_must_cover_the_plans_domain() -> None:
    """A guess is checked against the field's domain, as a value is: a plan is per route, not per plant."""
    from examples.logistics import Transportation, plant  # noqa: PLC0415

    with pytest.raises(BiltInputDimensionalityError, match=r"'shipment'.*missing dimensions: customer"):
        Transportation(shipment=ContinuousUnknown(guess=tensor([100.0, 100.0, 100.0], over=plant, unit=tonne)))


@pytest.mark.xfail(
    raises=ProposalNotImplementedError, reason="inequalities, ContinuousUnknown and Minimize are proposed"
)
def test_demand_beyond_supply_is_infeasible() -> None:
    """Customer 4 wants 100 t more than the plants can make between them: the error names the conflict."""
    from examples.logistics import Transportation, customer, linear_transportation, plant  # noqa: PLC0415

    problem = Transportation(
        shipment=ContinuousUnknown(),
        unit_cost=tensor(UNIT_COSTS, over=(plant, customer), unit=POUNDS / tonne),
        supply=tensor(SUPPLY, over=plant, unit=tonne),
        demand=tensor([250.0, 350.0, 400.0, 300.0], over=customer, unit=tonne),
        total_cost=Minimize(),
    )

    with linear_transportation, pytest.raises(BiltEvaluationError, match="infeasible") as raised:
        _ = problem.total_cost
    assert "supply_is_not_exceeded" in str(raised.value)
    assert "demand_is_met" in str(raised.value)


@pytest.mark.xfail(
    raises=ProposalNotImplementedError, reason="a tensor objective (a sweep of optimizations) is a deferred proposal"
)
def test_sweeps_independent_optimizations_over_a_scenario() -> None:
    """Supply over a `scenario` makes `total_cost` a tensor: each scenario is minimized on its own.

    Nothing couples scenarios (every equation is pointwise in `scenario`), so minimizing a
    tensor objective means one optimization per element. The plan's domain is at least
    `(plant, customer)`, and here it gains `scenario` from the supply.
    """
    from examples.logistics import Transportation, customer, linear_transportation, plant  # noqa: PLC0415

    scenario = dim("scenario")
    problem = Transportation(
        shipment=ContinuousUnknown(),
        unit_cost=tensor(UNIT_COSTS, over=(plant, customer), unit=POUNDS / tonne),
        supply=tensor([SUPPLY, SPARE_SUPPLY], over=(scenario, plant), unit=tonne),
        demand=tensor(DEMAND, over=customer, unit=tonne),
        total_cost=Minimize(),
    )

    with linear_transportation:
        np.testing.assert_allclose(values_over(problem.total_cost, POUNDS, scenario), [10_700.0, 10_400.0])
        np.testing.assert_allclose(
            values_over(problem.shipment, tonne, scenario, plant, customer),
            [OPTIMAL_PLAN, OPTIMAL_PLAN_WITH_SPARE_SUPPLY],
            atol=1e-9,
        )
