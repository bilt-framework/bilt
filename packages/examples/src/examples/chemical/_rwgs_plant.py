"""RWGS plant: topology plus external feed and product specifications.

Fresh feed and separator recycle join at the reactor inlet. The parent owns
fresh/product/waste pins; these count with opposite signs to the child pins
at their junctions. No explicit connection pass-through equations are needed.
"""

from typing import Annotated

from bilt_proposals import Connection, equation, field

from bilt import Implementation, Interface, QuantityTensor, system
from bilt.units.dimensions import DIMENSIONLESS
from examples.chemical._chemistry import MolarFlow, Ratio, SpeciesWeights, species
from examples.chemical._material_port import MaterialPort
from examples.chemical._reactor import Reactor
from examples.chemical._separator import Separator


@system
class RWGSPlant(metaclass=Interface):
    """Two public process components and three public material boundaries."""

    fresh: MaterialPort = field()
    product: MaterialPort = field()
    waste: MaterialPort = field()
    reactor: Reactor = field()
    separator: Separator = field()
    co2_mask: SpeciesWeights = field()
    h2_mask: SpeciesWeights = field()
    co_mask: SpeciesWeights = field()
    fresh_co2: MolarFlow = field()
    fresh_h2: MolarFlow = field()
    product_co: MolarFlow = field()
    syngas_ratio: Ratio = field()


@equation
def feed_junction(fresh: MaterialPort, reactor: Reactor, separator: Separator) -> Connection[MaterialPort]:
    """Fresh plus recycle enters the reactor."""
    return Connection(fresh, reactor.inlet, separator.recycle)


@equation
def reactor_effluent(reactor: Reactor, separator: Separator) -> Connection[MaterialPort]:
    """The reactor outlet feeds the separator."""
    return Connection(reactor.outlet, separator.inlet)


@equation
def product_boundary(product: MaterialPort, separator: Separator) -> Connection[MaterialPort]:
    """Expose the separator product as a plant outlet."""
    return Connection(product, separator.product)


@equation
def waste_boundary(waste: MaterialPort, separator: Separator) -> Connection[MaterialPort]:
    """Expose the separator waste as a plant outlet."""
    return Connection(waste, separator.waste)


@equation
def fresh_feed(
    fresh: MaterialPort,
    co2_mask: Annotated[QuantityTensor, DIMENSIONLESS],
    h2_mask: Annotated[QuantityTensor, DIMENSIONLESS],
    fresh_co2: MolarFlow,
    fresh_h2: MolarFlow,
) -> bool:
    """Fresh feed contains only CO2 and H2."""
    return fresh.molar_flow == co2_mask * fresh_co2 + h2_mask * fresh_h2


@equation
def carbon_monoxide_product(
    product: MaterialPort, co_mask: Annotated[QuantityTensor, DIMENSIONLESS], product_co: MolarFlow
) -> bool:
    """Expose positive CO product rate for forward and inverse requests."""
    return product_co == -(product.molar_flow * co_mask).sum(species)


@equation
def product_ratio(
    product: MaterialPort,
    h2_mask: Annotated[QuantityTensor, DIMENSIONLESS],
    product_co: MolarFlow,
    syngas_ratio: Ratio,
) -> bool:
    """The dry product H2/CO ratio fixes the fresh hydrogen requirement."""
    return -(product.molar_flow * h2_mask).sum(species) == syngas_ratio * product_co


rwgs_plant = Implementation(
    RWGSPlant,
    [
        feed_junction,
        reactor_effluent,
        product_boundary,
        waste_boundary,
        fresh_feed,
        carbon_monoxide_product,
        product_ratio,
    ],
)
