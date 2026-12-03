"""A methane/hydrogen combustor using sparse, named reaction terms.

Flows are in mol/s, temperatures in K, heat rates in W, heat capacities
in J/(mol K), and reaction heats in J/mol. Water remains gaseous.
"""

from bilt import Implementation, Interface, Tensor, axis, equation, field, system, tensor

SPECIES = axis("species")
REACTION = axis("reaction")
TERM = axis("reaction_term")

# CH4 + 2 O2 -> CO2 + 2 H2O; H2 + 0.5 O2 -> H2O.
# Each term is (reaction, species, signed stoichiometric coefficient).
REACTION_TERMS = {
    "methane_CH4": ("methane", "CH4", -1.0),
    "methane_O2": ("methane", "O2", -2.0),
    "methane_CO2": ("methane", "CO2", 1.0),
    "methane_H2O": ("methane", "H2O", 2.0),
    "hydrogen_H2": ("hydrogen", "H2", -1.0),
    "hydrogen_O2": ("hydrogen", "O2", -0.5),
    "hydrogen_H2O": ("hydrogen", "H2O", 1.0),
}

TERM_REACTION = tensor({name: term[0] for name, term in REACTION_TERMS.items()}, over=TERM)
TERM_SPECIES = tensor({name: term[1] for name, term in REACTION_TERMS.items()}, over=TERM)
COEFFICIENTS = tensor({name: term[2] for name, term in REACTION_TERMS.items()}, over=TERM)
FUEL_SPECIES = tensor({"methane": "CH4", "hydrogen": "H2"}, over=REACTION)

HEAT_OF_REACTION = tensor({"methane": 802_300.0, "hydrogen": 241_800.0}, over=REACTION)
MOLAR_CP = tensor({"CH4": 36.0, "H2": 29.0, "O2": 30.0, "N2": 30.0, "CO2": 45.0, "H2O": 36.0}, over=SPECIES)

REFERENCE_TEMPERATURE = 298.15


@system
class Combustor(metaclass=Interface):
    """Steady-state combustor with prescribed conversions and excess oxygen."""

    inlet: Tensor = field()
    conversion: Tensor = field()
    extent: Tensor = field()
    coefficients: Tensor = field()
    changes: Tensor = field()
    outlet: Tensor = field()
    heat_of_reaction: Tensor = field()
    heat_release: float = field()
    molar_cp: Tensor = field()
    inlet_temperature: float = field()
    outlet_temperature: float = field()


@equation
def reaction_extent(extent: Tensor, inlet: Tensor, conversion: Tensor) -> bool:
    """Compute each reaction extent from its fuel supply and conversion."""
    return extent == inlet.sel(SPECIES, FUEL_SPECIES) * conversion


@equation
def species_balance(changes: Tensor, coefficients: Tensor, extent: Tensor) -> bool:
    """Accumulate signed reaction terms onto the species axis."""
    return changes == (coefficients * extent.sel(REACTION, TERM_REACTION)).sum(
        TERM, group_by=TERM_SPECIES, into=SPECIES
    )


@equation
def outlet_balance(outlet: Tensor, inlet: Tensor, changes: Tensor) -> bool:
    """Conserve molar flows of individual species across the reactions."""
    return outlet == inlet + changes


@equation
def reaction_heat(heat_release: float, extent: Tensor, heat_of_reaction: Tensor) -> bool:
    """Sum lower-heating-value reaction heat rates."""
    return heat_release == (extent * heat_of_reaction).sum(REACTION)


@equation
def energy_balance(  # noqa: PLR0913, PLR0917
    inlet: Tensor,
    outlet: Tensor,
    molar_cp: Tensor,
    inlet_temperature: float,
    outlet_temperature: float,
    heat_release: float,
) -> bool:
    """Conserve sensible enthalpy plus chemical heat at constant molar cp."""
    return (
        (outlet * molar_cp).sum(SPECIES) * (outlet_temperature - REFERENCE_TEMPERATURE)
        == (inlet * molar_cp).sum(SPECIES) * (inlet_temperature - REFERENCE_TEMPERATURE) + heat_release
    )


combustor_implementation = Implementation(
    Combustor, [reaction_extent, species_balance, outlet_balance, reaction_heat, energy_balance]
)
