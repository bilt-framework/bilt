"""Energy-based linear elastic element for a future spatial rod model."""

import typing

from bilt import Implementation, Interface, Quantity, equation, field, grad, system
from bilt.units.dimensions import ENERGY, LENGTH

Extension = typing.Annotated[Quantity, LENGTH]
Energy = typing.Annotated[Quantity, ENERGY]
Stiffness = typing.Annotated[Quantity, ENERGY / LENGTH**2]
Force = typing.Annotated[Quantity, ENERGY / LENGTH]


@system
class ElasticElement(metaclass=Interface):
    """An axial element with prescribed linear elastic stiffness."""

    stiffness: Stiffness = field()
    extension: Extension = field()
    energy: Energy = field()
    force: Force = field()


@equation
def elastic_energy(energy: Energy, stiffness: Stiffness, extension: Extension) -> bool:
    """Define stored energy without specifying a force law."""
    return energy == 0.5 * stiffness * extension**2


@equation
def elastic_force(force: Force, energy: Energy, stiffness: Stiffness, extension: Extension) -> bool:
    """Derive the force conjugate to extension at fixed stiffness."""
    return force == grad(energy, wrt=extension, independent=(stiffness, extension), preview=True)


def elastic_element() -> Implementation:
    """Construct the acausal energy-based element."""
    return Implementation(ElasticElement, [elastic_energy, elastic_force])
