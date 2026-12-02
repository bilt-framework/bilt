"""Self-contained reduction and full graph from the public RWGS experiment.

Preserve the original equation topology, including the child boundary ports,
but remove chemical metadata, example wrappers and external dependencies.
"""

# ruff: noqa: D101, D103, INP001 - standalone benchmark equation fixtures

from typing import Annotated, TypedDict

from bilt import Domain, Implementation, Interface, Quantity, QuantityTensor, axis, equation, field, system, tensor
from bilt.units import UNITLESS, gram, mole, second
from bilt.units.dimensions import AMOUNT, DIMENSIONLESS, MASS, TIME

SPECIES = axis("species")
REACTIONS = axis("reaction")
MolarFlow = Annotated[Quantity, AMOUNT / TIME]
SpeciesFlows = Annotated[QuantityTensor, AMOUNT / TIME, Domain((SPECIES,))]
Coefficients = Annotated[QuantityTensor, DIMENSIONLESS, Domain((SPECIES,))]
StoichiometricMatrix = Annotated[QuantityTensor, DIMENSIONLESS, Domain((SPECIES, REACTIONS))]
ExtentRates = Annotated[QuantityTensor, AMOUNT / TIME, Domain((REACTIONS,))]
MolarMasses = Annotated[QuantityTensor, MASS / AMOUNT, Domain((SPECIES,))]
SpeciesMassFlows = Annotated[QuantityTensor, MASS / TIME, Domain((SPECIES,))]
Ratio = Annotated[Quantity, DIMENSIONLESS]
ReactionWeights = Annotated[QuantityTensor, DIMENSIONLESS, Domain((REACTIONS,))]
ONE = 1.0 * UNITLESS
FLOW = mole / second


@system
class ReactionNetwork(metaclass=Interface):
    """Steady-state species balances in molar or mass units."""

    coefficients: StoichiometricMatrix = field()
    extent_rates: ExtentRates = field()
    inlet: SpeciesFlows = field()
    changes: SpeciesFlows = field()
    outlet: SpeciesFlows = field()
    molar_masses: MolarMasses = field()
    inlet_mass_flow: SpeciesMassFlows = field()
    outlet_mass_flow: SpeciesMassFlows = field()


@equation
def network_changes(changes: SpeciesFlows, coefficients: StoichiometricMatrix, extent_rates: ExtentRates) -> bool:
    return changes == (coefficients * extent_rates).sum(REACTIONS)


@equation
def material_balance(inlet: SpeciesFlows, outlet: SpeciesFlows, changes: SpeciesFlows) -> bool:
    return outlet == inlet + changes


@equation
def inlet_mass_balance(inlet: SpeciesFlows, molar_masses: MolarMasses, inlet_mass_flow: SpeciesMassFlows) -> bool:
    return inlet_mass_flow == inlet * molar_masses


@equation
def outlet_mass_balance(outlet: SpeciesFlows, molar_masses: MolarMasses, outlet_mass_flow: SpeciesMassFlows) -> bool:
    return outlet_mass_flow == outlet * molar_masses


@system
class RWGSProcess(metaclass=Interface):
    """Ideal separation and recycle with a prescribed dry H2/CO product ratio."""

    coefficients: StoichiometricMatrix = field()
    molar_masses: MolarMasses = field()
    co2_mask: Coefficients = field()
    h2_mask: Coefficients = field()
    syngas_mask: Coefficients = field()
    rwgs_mask: ReactionWeights = field()
    methanation_mask: ReactionWeights = field()

    conversion: Ratio = field()
    selectivity: Ratio = field()
    co2_recycle_fraction: Ratio = field()
    h2_recycle_fraction: Ratio = field()
    syngas_ratio: Ratio = field()

    fresh_co2: MolarFlow = field()
    reactor_co2: MolarFlow = field()
    recycled_co2: MolarFlow = field()
    unreacted_co2: MolarFlow = field()
    converted_co2: MolarFlow = field()
    rwgs_extent: MolarFlow = field()
    methanation_extent: MolarFlow = field()
    extent_rates: ExtentRates = field()
    target_h2: MolarFlow = field()
    reactor_h2: MolarFlow = field()
    unreacted_h2: MolarFlow = field()
    recycled_h2: MolarFlow = field()
    changes: SpeciesFlows = field()

    inlet: SpeciesFlows = field()
    outlet: SpeciesFlows = field()
    recycle: SpeciesFlows = field()
    fresh: SpeciesFlows = field()
    product: SpeciesFlows = field()
    waste: SpeciesFlows = field()
    fresh_mass: SpeciesMassFlows = field()
    product_mass: SpeciesMassFlows = field()
    waste_mass: SpeciesMassFlows = field()


@equation
def carbon_feed(fresh_co2: MolarFlow, recycled_co2: MolarFlow, reactor_co2: MolarFlow) -> bool:
    return reactor_co2 == fresh_co2 + recycled_co2


@equation
def carbon_remaining(unreacted_co2: MolarFlow, reactor_co2: MolarFlow, converted_co2: MolarFlow) -> bool:
    return unreacted_co2 == reactor_co2 - converted_co2


@equation
def carbon_recycle(recycled_co2: MolarFlow, unreacted_co2: MolarFlow, co2_recycle_fraction: Ratio) -> bool:
    return recycled_co2 == unreacted_co2 * co2_recycle_fraction


@equation
def carbon_conversion(converted_co2: MolarFlow, reactor_co2: MolarFlow, conversion: Ratio) -> bool:
    return converted_co2 == reactor_co2 * conversion


@equation
def co_selectivity(rwgs_extent: MolarFlow, converted_co2: MolarFlow, selectivity: Ratio) -> bool:
    # Each reaction consumes one CO2 molecule per extent.
    return rwgs_extent == converted_co2 * selectivity


@equation
def methane_selectivity(methanation_extent: MolarFlow, converted_co2: MolarFlow, selectivity: Ratio) -> bool:
    return methanation_extent == converted_co2 * (ONE - selectivity)


@equation
def pack_extents(
    extent_rates: ExtentRates,
    rwgs_mask: ReactionWeights,
    methanation_mask: ReactionWeights,
    rwgs_extent: MolarFlow,
    methanation_extent: MolarFlow,
) -> bool:
    return extent_rates == rwgs_mask * rwgs_extent + methanation_mask * methanation_extent


@equation
def product_ratio(target_h2: MolarFlow, rwgs_extent: MolarFlow, syngas_ratio: Ratio) -> bool:
    # CO is produced only by RWGS, one mole per extent; all CO goes to product.
    return target_h2 == syngas_ratio * rwgs_extent


@equation
def hydrogen_remaining(
    unreacted_h2: MolarFlow, reactor_h2: MolarFlow, changes: SpeciesFlows, h2_mask: Coefficients
) -> bool:
    # The generic network determines the net H2 consumption.
    return unreacted_h2 == reactor_h2 + (changes * h2_mask).sum(SPECIES)


@equation
def hydrogen_recycle(recycled_h2: MolarFlow, unreacted_h2: MolarFlow, h2_recycle_fraction: Ratio) -> bool:
    return recycled_h2 == unreacted_h2 * h2_recycle_fraction


@equation
def hydrogen_product(target_h2: MolarFlow, unreacted_h2: MolarFlow, recycled_h2: MolarFlow) -> bool:
    return target_h2 == unreacted_h2 - recycled_h2


@equation
def reactor_feed(
    inlet: SpeciesFlows, co2_mask: Coefficients, h2_mask: Coefficients, reactor_co2: MolarFlow, reactor_h2: MolarFlow
) -> bool:
    return inlet == co2_mask * reactor_co2 + h2_mask * reactor_h2


@equation
def connect_coefficients(coefficients: StoichiometricMatrix, network: ReactionNetwork) -> bool:
    return coefficients == network.coefficients


@equation
def connect_extents(extent_rates: ExtentRates, network: ReactionNetwork) -> bool:
    return extent_rates == network.extent_rates


@equation
def connect_changes(changes: SpeciesFlows, network: ReactionNetwork) -> bool:
    return changes == network.changes


@equation
def connect_inlet(inlet: SpeciesFlows, network: ReactionNetwork) -> bool:
    return inlet == network.inlet


@equation
def connect_outlet(outlet: SpeciesFlows, network: ReactionNetwork) -> bool:
    return outlet == network.outlet


@equation
def recycle_stream(
    recycle: SpeciesFlows,
    co2_mask: Coefficients,
    h2_mask: Coefficients,
    recycled_co2: MolarFlow,
    recycled_h2: MolarFlow,
) -> bool:
    return recycle == co2_mask * recycled_co2 + h2_mask * recycled_h2


@equation
def fresh_feed(fresh: SpeciesFlows, inlet: SpeciesFlows, recycle: SpeciesFlows) -> bool:
    return fresh == inlet - recycle


@equation
def syngas_product(
    product: SpeciesFlows, outlet: SpeciesFlows, recycle: SpeciesFlows, syngas_mask: Coefficients
) -> bool:
    return product == (outlet - recycle) * syngas_mask


@equation
def waste_stream(waste: SpeciesFlows, outlet: SpeciesFlows, recycle: SpeciesFlows, product: SpeciesFlows) -> bool:
    return waste == outlet - recycle - product


@equation
def fresh_mass_flow(fresh_mass: SpeciesMassFlows, fresh: SpeciesFlows, molar_masses: MolarMasses) -> bool:
    return fresh_mass == fresh * molar_masses


@equation
def product_mass_flow(product_mass: SpeciesMassFlows, product: SpeciesFlows, molar_masses: MolarMasses) -> bool:
    return product_mass == product * molar_masses


@equation
def waste_mass_flow(waste_mass: SpeciesMassFlows, waste: SpeciesFlows, molar_masses: MolarMasses) -> bool:
    return waste_mass == waste * molar_masses


@system
class CarbonLoop(metaclass=Interface):
    fresh_co2: MolarFlow = field()
    reactor_co2: MolarFlow = field()
    recycled_co2: MolarFlow = field()
    unreacted_co2: MolarFlow = field()
    converted_co2: MolarFlow = field()
    conversion: Ratio = field()
    co2_recycle_fraction: Ratio = field()


def build_carbon_loop() -> Implementation:
    """Use exactly the four carbon balances from the full process."""
    return Implementation(CarbonLoop, [carbon_feed, carbon_remaining, carbon_recycle, carbon_conversion])


def build_process() -> Implementation:
    """Create fresh parent and child implementations for every trial."""
    reaction_network = Implementation(
        ReactionNetwork, [network_changes, material_balance, inlet_mass_balance, outlet_mass_balance]
    )
    return Implementation(
        RWGSProcess,
        [
            carbon_feed,
            carbon_remaining,
            carbon_recycle,
            carbon_conversion,
            co_selectivity,
            methane_selectivity,
            pack_extents,
            product_ratio,
            hydrogen_remaining,
            hydrogen_recycle,
            hydrogen_product,
            reactor_feed,
            connect_coefficients,
            connect_extents,
            connect_changes,
            connect_inlet,
            connect_outlet,
            recycle_stream,
            fresh_feed,
            syngas_product,
            waste_stream,
            fresh_mass_flow,
            product_mass_flow,
            waste_mass_flow,
        ],
        internal_implementations={"network": reaction_network},
    )


class CarbonInputs(TypedDict):
    fresh_co2: MolarFlow
    conversion: Ratio
    co2_recycle_fraction: Ratio


class ProcessInputs(CarbonInputs):
    selectivity: Ratio
    h2_recycle_fraction: Ratio
    syngas_ratio: Ratio
    coefficients: StoichiometricMatrix
    molar_masses: MolarMasses
    co2_mask: Coefficients
    h2_mask: Coefficients
    syngas_mask: Coefficients
    rwgs_mask: ReactionWeights
    methanation_mask: ReactionWeights


def carbon_inputs() -> CarbonInputs:
    """Common supplied values for both the isolated and embedded loop."""
    return {
        "fresh_co2": 20.0 * FLOW,
        "conversion": 0.5 * UNITLESS,
        "co2_recycle_fraction": 0.5 * UNITLESS,
    }


def process_inputs() -> ProcessInputs:
    """Fixed synthetic values; rows CH4, CO, CO2, H2, H2O, columns RWGS and methanation."""
    return {
        **carbon_inputs(),
        "selectivity": 0.8 * UNITLESS,
        "h2_recycle_fraction": 0.5 * UNITLESS,
        "syngas_ratio": 2.0 * UNITLESS,
        "coefficients": tensor([[0, 1], [1, 0], [-1, -1], [-1, -4], [1, 2]], over=(SPECIES, REACTIONS), unit=UNITLESS),
        "molar_masses": tensor([16.0, 28.0, 44.0, 2.0, 18.0], over=SPECIES, unit=gram / mole),
        "co2_mask": tensor([0, 0, 1, 0, 0], over=SPECIES, unit=UNITLESS),
        "h2_mask": tensor([0, 0, 0, 1, 0], over=SPECIES, unit=UNITLESS),
        "syngas_mask": tensor([0, 1, 0, 1, 0], over=SPECIES, unit=UNITLESS),
        "rwgs_mask": tensor([1, 0], over=REACTIONS, unit=UNITLESS),
        "methanation_mask": tensor([0, 1], over=REACTIONS, unit=UNITLESS),
    }
