"""Hitchcock's transportation problem: shipping from plants to customers at least cost.

    minimize    sum over p, c of unit_cost[p, c] shipment[p, c]
    subject to  sum over c of shipment[p, c] <= supply[p]     for every plant p
                sum over p of shipment[p, c] == demand[c]     for every customer c
                shipment[p, c] >= 0

The plan, `shipment`, is a tensor over `plant` and `customer`. The field declares that
domain as a minimum, so a request can leave the plan unknown without a guess: its
extents come from the data the request gives (`supply` over `plant`, `demand` over
`customer`), and a request may add dimensions of its own, such as a `scenario` to sweep.

A field is typed `QuantityTensor` only when the model needs it to be a tensor, and then
declares the minimum domain it needs: the plan, which is reduced along both axes, and the
totals those reductions give (`shipped_from` over `plant`, `delivered_to` over
`customer`). Every other field is a `Quantity` of any shape, since a scalar works too: a
flat `unit_cost`, the same `supply` at every plant, or a `total_cost` that is a scalar
unless a request adds a dimension (a sweep).

Pointwise relations take `Quantity` and apply to every element; reductions take
`QuantityTensor`. Neither repeats a domain: on an equation parameter a `Domain` is an
exact hint, which would rule out the extra dimensions a request may add.
"""

from typing import Annotated

from bilt_proposals import equation

from bilt import Domain, Implementation, Interface, Quantity, QuantityTensor, dim, field, system
from bilt.units import tonne
from bilt.units.dimensions import CURRENCY, MASS

plant = dim("plant")
customer = dim("customer")


@system
class Transportation(metaclass=Interface):
    """A plan for shipping goods from plants to customers, and what it costs."""

    shipment: Annotated[QuantityTensor, MASS, Domain((plant, customer))] = field()
    unit_cost: Annotated[Quantity, CURRENCY / MASS] = field()
    supply: Annotated[Quantity, MASS] = field()
    demand: Annotated[Quantity, MASS] = field()
    shipped_from: Annotated[QuantityTensor, MASS, Domain((plant,))] = field()
    delivered_to: Annotated[QuantityTensor, MASS, Domain((customer,))] = field()
    total_cost: Annotated[Quantity, CURRENCY] = field()


@equation
def shipped_from_is_total_per_plant(
    shipment: Annotated[QuantityTensor, MASS], shipped_from: Annotated[Quantity, MASS]
) -> bool:
    """`shipped_from` is what each plant ships, to every customer."""
    return shipped_from == shipment.sum(customer)


@equation
def delivered_to_is_total_per_customer(
    shipment: Annotated[QuantityTensor, MASS], delivered_to: Annotated[Quantity, MASS]
) -> bool:
    """`delivered_to` is what each customer receives, from every plant."""
    return delivered_to == shipment.sum(plant)


@equation
def total_cost_is_cost_of_every_shipment(
    shipment: Annotated[QuantityTensor, MASS],
    unit_cost: Annotated[Quantity, CURRENCY / MASS],
    total_cost: Annotated[Quantity, CURRENCY],
) -> bool:
    """`total_cost` is every shipment's tonnage at its route's unit cost."""
    return total_cost == (unit_cost * shipment).sum(plant).sum(customer)


@equation
def shipments_are_nonnegative(shipment: Annotated[Quantity, MASS]) -> bool:
    """Goods are never shipped from a customer back to a plant."""
    return shipment >= 0.0 * tonne


@equation
def supply_is_not_exceeded(shipped_from: Annotated[Quantity, MASS], supply: Annotated[Quantity, MASS]) -> bool:
    """No plant ships more than it can supply."""
    return shipped_from <= supply


@equation
def demand_is_met(delivered_to: Annotated[Quantity, MASS], demand: Annotated[Quantity, MASS]) -> bool:
    """Every customer receives exactly what it demands."""
    return delivered_to == demand


linear_transportation = Implementation(
    Transportation,
    [
        shipped_from_is_total_per_plant,
        delivered_to_is_total_per_customer,
        total_cost_is_cost_of_every_shipment,
        shipments_are_nonnegative,
        supply_is_not_exceeded,
        demand_is_met,
    ],
)
