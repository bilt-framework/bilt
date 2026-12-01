"""Helical spring of round wire: its stiffness, mass and size from its geometry and material."""

import math
from typing import Annotated

from bilt import Implementation, Interface, Quantity, equation, field, system
from bilt.units import UNITLESS
from bilt.units.dimensions import DIMENSIONLESS, FORCE, LENGTH, MASS, PRESSURE


@system
class HelicalSpring(metaclass=Interface):
    """A helical compression or tension spring, wound from round wire."""

    wire_diameter: Annotated[Quantity, LENGTH] = field()
    coil_diameter: Annotated[Quantity, LENGTH] = field()
    outer_diameter: Annotated[Quantity, LENGTH] = field()
    active_coils: Annotated[Quantity, DIMENSIONLESS] = field()
    shear_modulus: Annotated[Quantity, PRESSURE] = field()
    density: Annotated[Quantity, MASS / LENGTH**3] = field()
    stiffness: Annotated[Quantity, FORCE / LENGTH] = field()
    mass: Annotated[Quantity, MASS] = field()


@equation
def stiffness_is_spring_rate(
    wire_diameter: Annotated[Quantity, LENGTH],
    coil_diameter: Annotated[Quantity, LENGTH],
    active_coils: Annotated[Quantity, DIMENSIONLESS],
    shear_modulus: Annotated[Quantity, PRESSURE],
    stiffness: Annotated[Quantity, FORCE / LENGTH],
) -> bool:
    """The spring rate of a helical spring, k = G d^4 / (8 D^3 N)."""
    return stiffness == shear_modulus * wire_diameter**4 / (8.0 * coil_diameter**3 * active_coils)


@equation
def mass_is_mass_of_wire(
    wire_diameter: Annotated[Quantity, LENGTH],
    coil_diameter: Annotated[Quantity, LENGTH],
    active_coils: Annotated[Quantity, DIMENSIONLESS],
    density: Annotated[Quantity, MASS / LENGTH**3],
    mass: Annotated[Quantity, MASS],
) -> bool:
    """The wire's mass: length pi D (N + 2), with two inactive end coils, and area pi d^2 / 4."""
    return mass == density * (math.pi**2 / 4.0) * coil_diameter * wire_diameter**2 * (active_coils + 2.0 * UNITLESS)


@equation
def outer_diameter_is_coil_plus_wire(
    wire_diameter: Annotated[Quantity, LENGTH],
    coil_diameter: Annotated[Quantity, LENGTH],
    outer_diameter: Annotated[Quantity, LENGTH],
) -> bool:
    """The coil diameter is measured to the wire's center, so the outside adds one wire diameter."""
    return outer_diameter == coil_diameter + wire_diameter


round_wire_helical_spring = Implementation(
    HelicalSpring, [stiffness_is_spring_rate, mass_is_mass_of_wire, outer_diameter_is_coil_plus_wire]
)
