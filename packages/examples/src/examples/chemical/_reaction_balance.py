"""The tensor contraction from bilt-stoichiometry, independently executable today."""

from typing import Annotated

from bilt import Implementation, Interface, QuantityTensor, equation, field, system
from bilt.units.dimensions import AMOUNT, DIMENSIONLESS, TIME
from examples.chemical._chemistry import ExtentRates, SpeciesFlow, StoichiometricMatrix, reaction


@system
class ReactionBalance(metaclass=Interface):
    """Net species changes from a shared reaction matrix and extent rates."""

    coefficients: StoichiometricMatrix = field()
    extent_rates: ExtentRates = field()
    changes: SpeciesFlow = field()


@equation
def reaction_changes(
    changes: Annotated[QuantityTensor, AMOUNT / TIME],
    coefficients: Annotated[QuantityTensor, DIMENSIONLESS],
    extent_rates: Annotated[QuantityTensor, AMOUNT / TIME],
) -> bool:
    """Contract the reaction dimension, preserving species and any scenario dimensions."""
    return changes == (coefficients * extent_rates).sum(reaction)


reaction_balance = Implementation(ReactionBalance, [reaction_changes])
