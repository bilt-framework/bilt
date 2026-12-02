"""Two-reaction RWGS reactor with prescribed CO2 conversion and CO selectivity."""

from typing import Annotated

from bilt_proposals import field

from bilt import Implementation, Interface, QuantityTensor, equation, system
from bilt.units import UNITLESS, mole, second
from bilt.units.dimensions import AMOUNT, DIMENSIONLESS, TIME
from examples.chemical._chemistry import (
    ExtentRates,
    MolarFlow,
    Ratio,
    ReactionWeights,
    SpeciesFlow,
    SpeciesWeights,
    StoichiometricMatrix,
    species,
)
from examples.chemical._material_port import MaterialPort
from examples.chemical._reaction_balance import reaction_changes

ONE = 1.0 * UNITLESS


@system
class Reactor(metaclass=Interface):
    """Reactants enter at inlet, products leave at outlet (negative port flow)."""

    inlet: MaterialPort = field()
    outlet: MaterialPort = field()
    coefficients: StoichiometricMatrix = field()
    co2_mask: SpeciesWeights = field()
    rwgs_mask: ReactionWeights = field()
    methanation_mask: ReactionWeights = field()
    conversion: Ratio = field()
    selectivity: Ratio = field()
    converted_co2: MolarFlow = field()
    rwgs_extent: MolarFlow = field()
    methanation_extent: MolarFlow = field()
    extent_rates: ExtentRates = field()
    changes: SpeciesFlow = field()


@equation
def carbon_conversion(
    inlet: MaterialPort,
    co2_mask: Annotated[QuantityTensor, DIMENSIONLESS],
    converted_co2: MolarFlow,
    conversion: Ratio,
) -> bool:
    """Converted carbon dioxide is a fraction of the gross reactor feed."""
    return converted_co2 == (inlet.molar_flow * co2_mask).sum(species) * conversion


@equation
def co_selectivity(rwgs_extent: MolarFlow, converted_co2: MolarFlow, selectivity: Ratio) -> bool:
    """Each RWGS extent consumes one mole of CO2."""
    return rwgs_extent == converted_co2 * selectivity


@equation
def methane_selectivity(methanation_extent: MolarFlow, converted_co2: MolarFlow, selectivity: Ratio) -> bool:
    """The remaining converted CO2 goes to methanation."""
    return methanation_extent == converted_co2 * (ONE - selectivity)


@equation
def pack_extents(
    extent_rates: Annotated[QuantityTensor, AMOUNT / TIME],
    rwgs_mask: Annotated[QuantityTensor, DIMENSIONLESS],
    methanation_mask: Annotated[QuantityTensor, DIMENSIONLESS],
    rwgs_extent: MolarFlow,
    methanation_extent: MolarFlow,
) -> bool:
    """Pack the two process extents on the shared reaction dimension."""
    return extent_rates == rwgs_mask * rwgs_extent + methanation_mask * methanation_extent


@equation
def reactor_material_balance(
    inlet: MaterialPort, outlet: MaterialPort, changes: Annotated[QuantityTensor, AMOUNT / TIME]
) -> bool:
    """Sum of inward flows plus reaction production is zero, species by species."""
    return inlet.molar_flow + outlet.molar_flow + changes == 0.0 * (mole / second)


conversion_reactor = Implementation(
    Reactor,
    [carbon_conversion, co_selectivity, methane_selectivity, pack_extents, reaction_changes, reactor_material_balance],
)
