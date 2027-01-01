"""Scalar engineering models with correct and deliberately reversed laws."""

from typing import TYPE_CHECKING, Annotated

from bilt import Implementation, Interface, Quantity, equation, field, system
from bilt.units.dimensions import (
    CURRENT,
    DIMENSIONLESS,
    DYNAMIC_VISCOSITY,
    POWER,
    PRESSURE,
    RESISTANCE,
    TEMPERATURE,
    TIME,
    VOLTAGE,
)
from bilt.verification import verify_properties
from bilt.verification.properties import BoundaryValue, Conservation, DifferentialIdentity, Monotonicity, NonNegative

if TYPE_CHECKING:
    from bilt.verification import PropertyReport

Rate = Annotated[Quantity, TIME**-1]
Viscosity = Annotated[Quantity, DYNAMIC_VISCOSITY]
Stress = Annotated[Quantity, PRESSURE]
Dissipation = Annotated[Quantity, PRESSURE / TIME]
Current = Annotated[Quantity, CURRENT]
Resistance = Annotated[Quantity, RESISTANCE]
Voltage = Annotated[Quantity, VOLTAGE]
Power = Annotated[Quantity, POWER]
TemperatureDifference = Annotated[Quantity, TEMPERATURE]
Conductance = Annotated[Quantity, POWER / TEMPERATURE]


@system
class Shear(metaclass=Interface):
    """Scalar Newtonian shear and volumetric dissipation."""

    rate: Rate = field()
    viscosity: Viscosity = field()
    stress: Stress = field()
    dissipation: Dissipation = field()


@equation
def shear_stress(stress: Stress, viscosity: Viscosity, rate: Rate) -> bool:
    """Relate shear stress to the shear rate."""
    return stress == viscosity * rate


@equation
def reversed_stress(stress: Stress, viscosity: Viscosity, rate: Rate) -> bool:
    """Deliberately reverse the viscous stress law."""
    return stress == -viscosity * rate


@equation
def dissipated_power(dissipation: Dissipation, stress: Stress, rate: Rate) -> bool:
    """Compute volumetric dissipation from stress and shear rate."""
    return dissipation == stress * rate


def verify_shear(*, incorrect: bool = False) -> PropertyReport:
    """Check passive dissipation and the sign of the shear response."""
    model = Implementation(Shear, [reversed_stress if incorrect else shear_stress, dissipated_power])
    return verify_properties(
        model,
        (NonNegative("dissipation"), Monotonicity("stress", "rate", ("viscosity",))),
        independent=frozenset({"rate", "viscosity"}),
        assumptions={"viscosity": "nonnegative"},
        counterexamples=True,
        preview=True,
    )


@system
class ElectricalLink(metaclass=Interface):
    """Steady resistive link with explicit supplied and dissipated power."""

    current: Current = field()
    resistance: Resistance = field()
    voltage: Voltage = field()
    supplied: Power = field()
    dissipated: Power = field()


@equation
def ohmic_voltage(voltage: Voltage, current: Current, resistance: Resistance) -> bool:
    """Relate voltage to current through resistance."""
    return voltage == resistance * current


@equation
def supplied_power(supplied: Power, dissipated: Power) -> bool:
    """Balance supplied and dissipated power."""
    return supplied == dissipated


@equation
def resistor_power(dissipated: Power, resistance: Resistance, current: Current) -> bool:
    """Compute resistive dissipation."""
    return dissipated == resistance * current**2


@equation
def reversed_supplied_power(supplied: Power, dissipated: Power) -> bool:
    """Deliberately reverse the supplied power balance."""
    return supplied == -dissipated


def verify_resistor(*, incorrect: bool = False) -> PropertyReport:
    """Check the power balance and passive dissipation of a scalar resistor."""
    model = Implementation(
        ElectricalLink, [ohmic_voltage, reversed_supplied_power if incorrect else supplied_power, resistor_power]
    )
    return verify_properties(
        model,
        (Conservation((("supplied", 1), ("dissipated", -1))), NonNegative("dissipated")),
        independent=frozenset({"current", "resistance"}),
        assumptions={"resistance": "nonnegative"},
        counterexamples=True,
        preview=True,
    )


@system
class ThermalLink(metaclass=Interface):
    """Steady thermal link with a signed temperature difference."""

    delta: TemperatureDifference = field()
    conductance: Conductance = field()
    heat_flow: Power = field()
    received: Power = field()


@equation
def conductive_flow(heat_flow: Power, conductance: Conductance, delta: TemperatureDifference) -> bool:
    """Relate heat flow to the temperature difference."""
    return heat_flow == conductance * delta


@equation
def received_heat(received: Power, heat_flow: Power) -> bool:
    """Balance heat flow and received heat."""
    return received == heat_flow


@equation
def reversed_received_heat(received: Power, heat_flow: Power) -> bool:
    """Deliberately reverse the received heat balance."""
    return received == -heat_flow


def verify_thermal_link(*, incorrect: bool = False) -> PropertyReport:
    """Check heat transfer monotonicity and signed energy balance of a steady link."""
    model = Implementation(ThermalLink, [conductive_flow, reversed_received_heat if incorrect else received_heat])
    return verify_properties(
        model,
        (
            Monotonicity("heat_flow", "delta", ("conductance",)),
            Conservation((("heat_flow", 1), ("received", -1))),
        ),
        independent=frozenset({"delta", "conductance"}),
        assumptions={"conductance": "nonnegative"},
        counterexamples=True,
        preview=True,
    )


Strain = Annotated[Quantity, DIMENSIONLESS]


@system
class ElasticSolid(metaclass=Interface):
    """Uniaxial linear elasticity with stored energy density."""

    modulus: Stress = field()
    strain: Strain = field()
    stress: Stress = field()
    energy_density: Stress = field()


@equation
def elastic_stress(stress: Stress, modulus: Stress, strain: Strain) -> bool:
    """Relate stress to strain."""
    return stress == modulus * strain


@equation
def elastic_energy(energy_density: Stress, modulus: Stress, strain: Strain) -> bool:
    """Compute the stored energy density."""
    return energy_density == 0.5 * modulus * strain**2


@equation
def wrong_elastic_energy(energy_density: Stress, modulus: Stress, strain: Strain) -> bool:
    """Omit the energy coefficient deliberately."""
    return energy_density == modulus * strain**2


def verify_elasticity(*, incorrect: bool = False) -> PropertyReport:
    """Check work conjugacy and reference values at fixed modulus."""
    return verify_properties(
        Implementation(ElasticSolid, [elastic_stress, wrong_elastic_energy if incorrect else elastic_energy]),
        (
            DifferentialIdentity("energy_density", "strain", "stress", ("modulus",)),
            BoundaryValue("stress", (("strain", 0),), 0, ("modulus",)),
            BoundaryValue("energy_density", (("strain", 0),), 0, ("modulus",)),
        ),
        independent=frozenset({"modulus", "strain"}),
        assumptions={"modulus": "nonnegative"},
        counterexamples=True,
        preview=True,
    )


@system
class SeriesResistance(metaclass=Interface):
    """Two resistors in series with dependent total resistance."""

    current: Current = field()
    first: Resistance = field()
    second: Resistance = field()
    resistance: Resistance = field()
    voltage: Voltage = field()


@equation
def total_resistance(resistance: Resistance, first: Resistance, second: Resistance) -> bool:
    """Compute the equivalent resistance of a series pair."""
    return resistance == first + second


@equation
def wrong_ohmic_voltage(voltage: Voltage, current: Current, resistance: Resistance) -> bool:
    """Double the voltage coefficient deliberately."""
    return voltage == 2 * resistance * current


def verify_resistor_tangent(*, incorrect: bool = False) -> PropertyReport:
    """Check the exact voltage tangent against the independently modelled resistance."""
    return verify_properties(
        Implementation(SeriesResistance, [total_resistance, wrong_ohmic_voltage if incorrect else ohmic_voltage]),
        (
            DifferentialIdentity("voltage", "current", "resistance", ("first", "second")),
            BoundaryValue("voltage", (("current", 0),), 0, ("first", "second")),
        ),
        independent=frozenset({"current", "first", "second"}),
        assumptions={"first": "nonnegative", "second": "nonnegative"},
        counterexamples=True,
        preview=True,
    )
