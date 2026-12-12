"""Small scalar engineering families for preview mathematical verification."""

from typing import TYPE_CHECKING

from bilt.units.dimensions import (
    CURRENT,
    DIMENSIONLESS,
    DYNAMIC_VISCOSITY,
    ENERGY,
    LENGTH,
    MASS,
    POWER,
    PRESSURE,
    RESISTANCE,
    TEMPERATURE,
    TIME,
    VOLTAGE,
)
from bilt.verification import synthesize_constitutive
from bilt.verification.properties import BoundaryValue, DifferentialIdentity, NonNegative, Odd

if TYPE_CHECKING:
    from bilt.verification import ConstitutiveSynthesis


def mechanics(*, complete: bool = True) -> ConstitutiveSynthesis:
    """Identify kinetic energy and momentum, with optional inertia information."""
    identity = DifferentialIdentity("energy", "velocity", "momentum", ("mass",))
    inertia = DifferentialIdentity("momentum", "velocity", "mass", ("mass",))
    return synthesize_constitutive(
        {"mass": MASS, "velocity": LENGTH / TIME},
        {"energy": ENERGY, "momentum": MASS * LENGTH / TIME},
        (identity, inertia) if complete else (identity,),
        assumptions={"mass": "nonnegative"},
        preview=True,
    )


def elasticity(*, complete: bool = True) -> ConstitutiveSynthesis:
    """Identify uniaxial stress and energy density for a linear elastic solid."""
    energy = DifferentialIdentity("energy_density", "strain", "stress", ("modulus",))
    tangent = DifferentialIdentity("stress", "strain", "modulus", ("modulus",))
    stress_free = BoundaryValue("stress", (("strain", 0),), 0, ("modulus",))
    energy_free = BoundaryValue("energy_density", (("strain", 0),), 0, ("modulus",))
    return synthesize_constitutive(
        {"modulus": PRESSURE, "strain": DIMENSIONLESS},
        {"energy_density": PRESSURE, "stress": PRESSURE},
        (energy, tangent, stress_free, energy_free) if complete else (energy,),
        assumptions={"modulus": "nonnegative"},
        preview=True,
    )


def viscous_shear(*, complete: bool = True) -> ConstitutiveSynthesis:
    """Identify scalar Newtonian shear stress using the specified viscosity."""
    tangent = DifferentialIdentity("stress", "rate", "viscosity", ("viscosity",))
    parity = Odd("stress", "rate", ("viscosity",))
    return synthesize_constitutive(
        {"rate": TIME**-1, "viscosity": DYNAMIC_VISCOSITY},
        {"stress": PRESSURE},
        (parity, tangent) if complete else (parity,),
        assumptions={"viscosity": "nonnegative"},
        preview=True,
    )


def resistor(*, complete: bool = True) -> ConstitutiveSynthesis:
    """Identify Ohmic voltage and retain sufficient power sign constraints."""
    tangent = DifferentialIdentity("voltage", "current", "resistance", ("resistance",))
    # Dimensions alone permit an arbitrary multiplier of R * I**2.
    return synthesize_constitutive(
        {"current": CURRENT, "resistance": RESISTANCE},
        {"voltage": VOLTAGE, "power": POWER},
        (tangent, NonNegative("power")) if complete else (NonNegative("power"),),
        assumptions={"resistance": "nonnegative"},
        preview=True,
    )


def thermal_link(*, complete: bool = True) -> ConstitutiveSynthesis:
    """Identify heat flow from a prescribed thermal conductance."""
    tangent = DifferentialIdentity("heat_flow", "delta", "conductance", ("conductance",))
    parity = Odd("heat_flow", "delta", ("conductance",))
    return synthesize_constitutive(
        {"delta": TEMPERATURE, "conductance": POWER / TEMPERATURE},
        {"heat_flow": POWER},
        (parity, tangent) if complete else (parity,),
        assumptions={"conductance": "nonnegative"},
        preview=True,
    )
