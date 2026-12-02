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

SPECIES_ORDER = ("CH4", "CO", "CO2", "H2", "H2O")
REACTION_ORDER = ("rwgs", "methanation")
ELEMENT_ORDER = ("C", "H", "O")

# CO2 + H2 -> CO + H2O; CO2 + 4 H2 -> CH4 + 2 H2O.
COEFFICIENT_VALUES = ((0, 1), (1, 0), (-1, -1), (-1, -4), (1, 2))
ATOM_COUNTS = ((1, 1, 1, 0, 0), (4, 0, 0, 2, 2), (0, 1, 2, 0, 1))
COEFFICIENTS = tensor(COEFFICIENT_VALUES, over=(species, reaction), unit=UNITLESS)
MOLAR_MASSES = tensor([16.0, 28.0, 44.0, 2.0, 18.0], over=species, unit=gram / mole)
CO2_MASK = tensor([0.0, 0.0, 1.0, 0.0, 0.0], over=species, unit=UNITLESS)
H2_MASK = tensor([0.0, 0.0, 0.0, 1.0, 0.0], over=species, unit=UNITLESS)
CO_MASK = tensor([0.0, 1.0, 0.0, 0.0, 0.0], over=species, unit=UNITLESS)
SYNGAS_MASK = tensor([0.0, 1.0, 0.0, 1.0, 0.0], over=species, unit=UNITLESS)
RWGS_MASK = tensor([1.0, 0.0], over=reaction, unit=UNITLESS)
METHANATION_MASK = tensor([0.0, 1.0], over=reaction, unit=UNITLESS)
