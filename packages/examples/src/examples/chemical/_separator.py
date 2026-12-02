"""Ideal species-wise recycle, product recovery and waste separation."""

from typing import Annotated

from bilt_proposals import field

from bilt import Implementation, Interface, QuantityTensor, equation, system
from bilt.units import mole, second
from bilt.units.dimensions import DIMENSIONLESS
from examples.chemical._chemistry import SpeciesWeights
from examples.chemical._material_port import MaterialPort


@system
class Separator(metaclass=Interface):
    """Prescribed recovery fractions; no pressure, temperature or equilibrium model."""

    inlet: MaterialPort = field()
    recycle: MaterialPort = field()
    product: MaterialPort = field()
    waste: MaterialPort = field()
    recycle_fraction: SpeciesWeights = field()
    product_mask: SpeciesWeights = field()


@equation
def recycle_recovery(
    inlet: MaterialPort, recycle: MaterialPort, recycle_fraction: Annotated[QuantityTensor, DIMENSIONLESS]
) -> bool:
    """A prescribed fraction of each incoming species leaves for recycle."""
    return recycle.molar_flow == -inlet.molar_flow * recycle_fraction


@equation
def syngas_recovery(
    inlet: MaterialPort,
    recycle: MaterialPort,
    product: MaterialPort,
    product_mask: Annotated[QuantityTensor, DIMENSIONLESS],
) -> bool:
    """Recover CO and H2 after removing recycle."""
    return product.molar_flow == -(inlet.molar_flow + recycle.molar_flow) * product_mask


@equation
def separator_material_balance(
    inlet: MaterialPort, recycle: MaterialPort, product: MaterialPort, waste: MaterialPort
) -> bool:
    """All species not recovered in product or recycle leave as waste."""
    return inlet.molar_flow + recycle.molar_flow + product.molar_flow + waste.molar_flow == 0.0 * (mole / second)


ideal_separator = Implementation(Separator, [recycle_recovery, syngas_recovery, separator_material_balance])
