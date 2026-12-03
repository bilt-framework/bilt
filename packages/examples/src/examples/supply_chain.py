"""Many-to-many demand allocation and upstream emissions accounting."""

from bilt import Implementation, Interface, Tensor, axis, equation, field, system, tensor

SUPPLIER = axis("supplier")
CUSTOMER = axis("customer")
ROUTE = axis("route")

SUPPLIERS = tensor({"north_A": "north", "north_B": "north", "south_A": "south", "south_B": "south"}, over=ROUTE)
CUSTOMERS = tensor({"north_A": "A", "north_B": "B", "south_A": "A", "south_B": "B"}, over=ROUTE)


@system
class SupplyChain(metaclass=Interface):
    """Allocate customer demand to suppliers using known route shares."""

    demand: Tensor = field()
    share: Tensor = field()
    shipment: Tensor = field()
    supplied: Tensor = field()
    delivered: Tensor = field()
    production_intensity: Tensor = field()
    transport_intensity: Tensor = field()
    route_emissions: Tensor = field()
    customer_emissions: Tensor = field()
    total_emissions: float = field()


@equation
def allocate_demand(shipment: Tensor, share: Tensor, demand: Tensor) -> bool:
    """Allocate demand using route-specific shares."""
    return shipment == share * demand.sel(CUSTOMER, CUSTOMERS)


@equation
def supplier_output(supplied: Tensor, shipment: Tensor) -> bool:
    """Sum the demand allocated to each supplier."""
    return supplied == shipment.sum(ROUTE, group_by=SUPPLIERS, into=SUPPLIER)


@equation
def customer_delivery(delivered: Tensor, shipment: Tensor) -> bool:
    """Sum shipments arriving at each customer."""
    return delivered == shipment.sum(ROUTE, group_by=CUSTOMERS, into=CUSTOMER)


@equation
def shipment_emissions(
    route_emissions: Tensor, shipment: Tensor, production_intensity: Tensor, transport_intensity: Tensor
) -> bool:
    """Combine production and transport emissions per shipment."""
    return route_emissions == shipment * (production_intensity.sel(SUPPLIER, SUPPLIERS) + transport_intensity)


@equation
def allocated_emissions(customer_emissions: Tensor, route_emissions: Tensor) -> bool:
    """Allocate route emissions back to each customer."""
    return customer_emissions == route_emissions.sum(ROUTE, group_by=CUSTOMERS, into=CUSTOMER)


@equation
def total_impact(total_emissions: float, customer_emissions: Tensor) -> bool:
    """Aggregate customer emissions to the total inventory."""
    return total_emissions == customer_emissions.sum(CUSTOMER)


supply_chain_implementation = Implementation(
    SupplyChain,
    [allocate_demand, supplier_output, customer_delivery, shipment_emissions, allocated_emissions, total_impact],
)
