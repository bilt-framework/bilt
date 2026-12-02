"""Fixed RWGS/methanation data adapted from bilt-stoichiometry's worked RWGS example.

Species order is canonical: CH4, CO, CO2, H2, H2O. Reaction order is RWGS,
methanation. The example declares these data explicitly rather than depending
on another package or generating equations dynamically.
"""

from typing import Annotated

from bilt import Domain, Quantity, QuantityTensor, dim, tensor
from bilt.units import UNITLESS, gram, mole
from bilt.units.dimensions import AMOUNT, DIMENSIONLESS, TIME

species = dim("species")
reaction = dim("reaction")

SpeciesFlow = Annotated[QuantityTensor, AMOUNT / TIME, Domain((species,))]
ExtentRates = Annotated[QuantityTensor, AMOUNT / TIME, Domain((reaction,))]
StoichiometricMatrix = Annotated[QuantityTensor, DIMENSIONLESS, Domain((species, reaction))]
SpeciesWeights = Annotated[QuantityTensor, DIMENSIONLESS, Domain((species,))]
ReactionWeights = Annotated[QuantityTensor, DIMENSIONLESS, Domain((reaction,))]
MolarFlow = Annotated[Quantity, AMOUNT / TIME]
Ratio = Annotated[Quantity, DIMENSIONLESS]

# The same nested coefficient declaration as the electrical incidence example.
STOICHIOMETRY = {
    "rwgs": {"CO2": -1, "H2": -1, "CO": +1, "H2O": +1},
    "methanation": {"CO2": -1, "H2": -4, "CH4": +1, "H2O": +2},
}
SPECIES_ATOMS = {
    "CH4": {"C": 1, "H": 4},
    "CO": {"C": 1, "O": 1},
    "CO2": {"C": 1, "O": 2},
    "H2": {"H": 2},
    "H2O": {"H": 2, "O": 1},
}
ATOMIC_MASSES = {"C": 12.0, "H": 1.0, "O": 16.0}
SPECIES_ORDER = tuple(sorted(SPECIES_ATOMS))
REACTION_ORDER = tuple(STOICHIOMETRY)
ELEMENT_ORDER = tuple(ATOMIC_MASSES)
COEFFICIENT_VALUES = tuple(tuple(column.get(name, 0) for column in STOICHIOMETRY.values()) for name in SPECIES_ORDER)
ATOM_COUNTS = tuple(tuple(SPECIES_ATOMS[name].get(element, 0) for name in SPECIES_ORDER) for element in ELEMENT_ORDER)
COEFFICIENTS = tensor(COEFFICIENT_VALUES, over=(species, reaction), unit=UNITLESS)
MOLAR_MASSES = tensor(
    [sum(ATOMIC_MASSES[element] * count for element, count in SPECIES_ATOMS[name].items()) for name in SPECIES_ORDER],
    over=species,
    unit=gram / mole,
)
CO2_MASK = tensor([float(name == "CO2") for name in SPECIES_ORDER], over=species, unit=UNITLESS)
H2_MASK = tensor([float(name == "H2") for name in SPECIES_ORDER], over=species, unit=UNITLESS)
CO_MASK = tensor([float(name == "CO") for name in SPECIES_ORDER], over=species, unit=UNITLESS)
SYNGAS_MASK = tensor([float(name in ("CO", "H2")) for name in SPECIES_ORDER], over=species, unit=UNITLESS)
RWGS_MASK = tensor([float(name == "rwgs") for name in REACTION_ORDER], over=reaction, unit=UNITLESS)
METHANATION_MASK = tensor([float(name == "methanation") for name in REACTION_ORDER], over=reaction, unit=UNITLESS)
