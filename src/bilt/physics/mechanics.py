"""Experimental scalar Newtonian mechanics quantity kinds and theory templates.

The theories describe separate physical scopes. Neither the annotations nor
the expectations assert applicability or add constraints to a Bilt model.
"""

from typing import Annotated

from bilt.core._physical_theory import ApplicabilityCondition, CoordinateSign, PhysicalTheory
from bilt.units import Quantity
from bilt.units.dimensions import ENERGY, FORCE, LENGTH, MASS, TIME
from bilt.verification.properties import (
    BoundaryValue,
    Convexity,
    DifferentialIdentity,
    Monotonicity,
    NonNegative,
    QuantityKind,
)

__all__ = [
    "DISPLACEMENT",
    "ELASTIC_ENERGY",
    "ELASTIC_FORCE",
    "KINETIC_ENERGY",
    "MASS_KIND",
    "MOMENTUM",
    "STIFFNESS",
    "VELOCITY",
    "Displacement",
    "ElasticEnergy",
    "ElasticForce",
    "KineticEnergy",
    "Mass",
    "Momentum",
    "Stiffness",
    "Velocity",
    "linear_elasticity",
    "newtonian_mechanics",
]

MASS_KIND = QuantityKind("mechanics.mass", MASS)
VELOCITY = QuantityKind("mechanics.velocity", LENGTH / TIME)
KINETIC_ENERGY = QuantityKind("mechanics.kinetic_energy", ENERGY)
MOMENTUM = QuantityKind("mechanics.momentum", MASS * LENGTH / TIME)

Mass = Annotated[Quantity, MASS, MASS_KIND]
Velocity = Annotated[Quantity, LENGTH / TIME, VELOCITY]
KineticEnergy = Annotated[Quantity, ENERGY, KINETIC_ENERGY]
Momentum = Annotated[Quantity, MASS * LENGTH / TIME, MOMENTUM]

newtonian_mechanics = PhysicalTheory(
    name="Scalar Newtonian particle mechanics",
    properties=(
        DifferentialIdentity(KINETIC_ENERGY, VELOCITY, MOMENTUM, (MASS_KIND,)),
        NonNegative(KINETIC_ENERGY),
        Convexity(KINETIC_ENERGY, (VELOCITY,), (MASS_KIND,)),
        BoundaryValue(KINETIC_ENERGY, ((VELOCITY, 0),), 0, (MASS_KIND,)),
        Monotonicity(MOMENTUM, VELOCITY, (MASS_KIND,)),
    ),
    conditions=(
        ApplicabilityCondition("mechanics.particle", "All quantities refer to the same particle."),
        ApplicabilityCondition("mechanics.scalar_newtonian", "One-dimensional nonrelativistic Newtonian motion."),
        ApplicabilityCondition("mechanics.frame", "Velocity, momentum and kinetic energy share an inertial frame."),
        ApplicabilityCondition("mechanics.fixed_mass", "Mass is independent of velocity."),
    ),
    assumptions=(CoordinateSign(MASS_KIND, "nonnegative"),),
)

DISPLACEMENT = QuantityKind("mechanics.displacement", LENGTH)
ELASTIC_ENERGY = QuantityKind("mechanics.elastic_energy", ENERGY)
ELASTIC_FORCE = QuantityKind("mechanics.elastic_force", FORCE)
STIFFNESS = QuantityKind("mechanics.stiffness", FORCE / LENGTH)

Displacement = Annotated[Quantity, LENGTH, DISPLACEMENT]
ElasticEnergy = Annotated[Quantity, ENERGY, ELASTIC_ENERGY]
ElasticForce = Annotated[Quantity, FORCE, ELASTIC_FORCE]
Stiffness = Annotated[Quantity, FORCE / LENGTH, STIFFNESS]

# ElasticForce is the work-conjugate applied force, not the negative restoring
# force. The reference displacement is stress-free and has zero stored energy.
linear_elasticity = PhysicalTheory(
    name="Scalar linear elastic element",
    properties=(
        DifferentialIdentity(ELASTIC_ENERGY, DISPLACEMENT, ELASTIC_FORCE, (STIFFNESS,)),
        NonNegative(ELASTIC_ENERGY),
        Convexity(ELASTIC_ENERGY, (DISPLACEMENT,), (STIFFNESS,)),
        BoundaryValue(ELASTIC_ENERGY, ((DISPLACEMENT, 0),), 0, (STIFFNESS,)),
        Monotonicity(ELASTIC_FORCE, DISPLACEMENT, (STIFFNESS,)),
    ),
    conditions=(
        ApplicabilityCondition(
            "mechanics.elastic_element", "All quantities refer to one scalar linear elastic element."
        ),
        ApplicabilityCondition(
            "mechanics.elastic_reference", "Zero displacement is stress-free with zero stored energy."
        ),
        ApplicabilityCondition(
            "mechanics.elastic_force", "Force is work-conjugate applied force, not restoring force."
        ),
        ApplicabilityCondition("mechanics.fixed_stiffness", "Stiffness is independent of displacement."),
    ),
    assumptions=(CoordinateSign(STIFFNESS, "nonnegative"),),
)
