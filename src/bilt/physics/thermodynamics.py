"""Scoped scalar thermodynamic expectations for preview verification.

Each theory requires explicit applicability assertions. Rates are total
rates for one control volume, not arbitrary individual port quantities.
"""

from typing import Annotated

from bilt.core._physical_theory import ApplicabilityCondition, PhysicalTheory
from bilt.units import Quantity
from bilt.units.dimensions import DIMENSIONLESS, ENERGY, MASS, POWER, PRESSURE, TEMPERATURE, TIME, VOLUME
from bilt.verification.properties import Bounds, Conservation, DifferentialIdentity, NonNegative, QuantityKind

__all__ = [
    "EFFICIENCY",
    "ENERGY_IN",
    "ENERGY_LOSS",
    "ENERGY_OUT",
    "ENTROPY_GENERATION",
    "MASS_IN",
    "MASS_OUT",
    "SPECIFIC_ENTHALPY",
    "SPECIFIC_ENTROPY",
    "SPECIFIC_VOLUME",
    "THERMODYNAMIC_PRESSURE",
    "THERMODYNAMIC_TEMPERATURE",
    "Efficiency",
    "EnergyIn",
    "EnergyLoss",
    "EnergyOut",
    "EntropyGeneration",
    "MassIn",
    "MassOut",
    "SpecificEnthalpy",
    "SpecificEntropy",
    "SpecificVolume",
    "ThermodynamicPressure",
    "ThermodynamicTemperature",
    "conversion_efficiency",
    "enthalpy_identities",
    "entropy_admissibility",
    "steady_energy_balance",
    "steady_mass_balance",
]

MASS_IN = QuantityKind("thermodynamics.mass_in", MASS / TIME)
MASS_OUT = QuantityKind("thermodynamics.mass_out", MASS / TIME)
ENERGY_IN = QuantityKind("thermodynamics.energy_in", POWER)
ENERGY_OUT = QuantityKind("thermodynamics.energy_out", POWER)
ENERGY_LOSS = QuantityKind("thermodynamics.energy_loss", POWER)
ENTROPY_GENERATION = QuantityKind("thermodynamics.entropy_generation", POWER / TEMPERATURE)
EFFICIENCY = QuantityKind("thermodynamics.efficiency", DIMENSIONLESS)
SPECIFIC_ENTHALPY = QuantityKind("thermodynamics.specific_enthalpy", ENERGY / MASS)
SPECIFIC_ENTROPY = QuantityKind("thermodynamics.specific_entropy", ENERGY / (MASS * TEMPERATURE))
THERMODYNAMIC_TEMPERATURE = QuantityKind("thermodynamics.temperature", TEMPERATURE)
THERMODYNAMIC_PRESSURE = QuantityKind("thermodynamics.pressure", PRESSURE)
SPECIFIC_VOLUME = QuantityKind("thermodynamics.specific_volume", VOLUME / MASS)

MassIn = Annotated[Quantity, MASS / TIME, MASS_IN]
MassOut = Annotated[Quantity, MASS / TIME, MASS_OUT]
EnergyIn = Annotated[Quantity, POWER, ENERGY_IN]
EnergyOut = Annotated[Quantity, POWER, ENERGY_OUT]
EnergyLoss = Annotated[Quantity, POWER, ENERGY_LOSS]
EntropyGeneration = Annotated[Quantity, POWER / TEMPERATURE, ENTROPY_GENERATION]
Efficiency = Annotated[Quantity, DIMENSIONLESS, EFFICIENCY]
SpecificEnthalpy = Annotated[Quantity, ENERGY / MASS, SPECIFIC_ENTHALPY]
SpecificEntropy = Annotated[Quantity, ENERGY / (MASS * TEMPERATURE), SPECIFIC_ENTROPY]
ThermodynamicTemperature = Annotated[Quantity, TEMPERATURE, THERMODYNAMIC_TEMPERATURE]
ThermodynamicPressure = Annotated[Quantity, PRESSURE, THERMODYNAMIC_PRESSURE]
SpecificVolume = Annotated[Quantity, VOLUME / MASS, SPECIFIC_VOLUME]

steady_mass_balance = PhysicalTheory(
    name="Steady control-volume total mass balance",
    properties=(Conservation(((MASS_IN, 1), (MASS_OUT, -1))),),
    conditions=(
        ApplicabilityCondition("thermodynamics.mass_scope", "All rates refer to the same control volume."),
        ApplicabilityCondition("thermodynamics.steady_mass", "No mass accumulation or unaccounted mass transfer."),
        ApplicabilityCondition(
            "thermodynamics.mass_totals", "All inlet and outlet mass rates are aggregated separately."
        ),
    ),
)

steady_energy_balance = PhysicalTheory(
    name="Steady control-volume energy balance with explicitly accounted losses",
    properties=(Conservation(((ENERGY_IN, 1), (ENERGY_OUT, -1), (ENERGY_LOSS, -1))),),
    conditions=(
        ApplicabilityCondition("thermodynamics.energy_scope", "All energy rates refer to the same control volume."),
        ApplicabilityCondition("thermodynamics.steady_energy", "No net energy accumulation."),
        ApplicabilityCondition(
            "thermodynamics.energy_totals",
            "Input, useful output and loss rates account for all energy transfers without overlap.",
        ),
    ),
)

entropy_admissibility = PhysicalTheory(
    name="Nonnegative total entropy generation rate",
    properties=(NonNegative(ENTROPY_GENERATION),),
    conditions=(
        ApplicabilityCondition(
            "thermodynamics.entropy_generation",
            "The dependent quantity is total irreversible entropy generation, not entropy change or transfer.",
        ),
    ),
)

conversion_efficiency = PhysicalTheory(
    name="Energy conversion efficiency",
    properties=(Bounds(EFFICIENCY, 0, 1),),
    conditions=(
        ApplicabilityCondition(
            "thermodynamics.efficiency_definition",
            "Efficiency is useful energy output divided by total energy input on the same basis.",
        ),
        ApplicabilityCondition(
            "thermodynamics.efficiency_domain",
            "Positive total input, nonnegative useful output, no net release of stored energy or omitted input.",
        ),
        ApplicabilityCondition(
            "thermodynamics.efficiency_metric", "Not a heat-pump coefficient of performance or another gain metric."
        ),
    ),
)

enthalpy_identities = PhysicalTheory(
    name="Fixed-composition simple compressible specific enthalpy identities",
    properties=(
        DifferentialIdentity(SPECIFIC_ENTHALPY, SPECIFIC_ENTROPY, THERMODYNAMIC_TEMPERATURE, (THERMODYNAMIC_PRESSURE,)),
        DifferentialIdentity(SPECIFIC_ENTHALPY, THERMODYNAMIC_PRESSURE, SPECIFIC_VOLUME, (SPECIFIC_ENTROPY,)),
    ),
    conditions=(
        ApplicabilityCondition(
            "thermodynamics.enthalpy_scope", "All quantities refer to the same equilibrium simple compressible state."
        ),
        ApplicabilityCondition(
            "thermodynamics.fixed_composition", "Composition is fixed and no additional work coordinates vary."
        ),
        ApplicabilityCondition(
            "thermodynamics.coherent_state",
            "Specific quantities share a mass basis; temperature and pressure use absolute-zero coherent magnitudes.",
        ),
    ),
)
