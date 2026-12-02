"""Minimal material connector for isothermal species balances, not a fluid stream model."""

from bilt_proposals import field

from bilt import Interface, system
from examples.chemical._chemistry import SpeciesFlow


@system
class MaterialPort(metaclass=Interface):
    """Species molar flows are positive into a component and conserved at a junction."""

    molar_flow: SpeciesFlow = field(flow=True)
