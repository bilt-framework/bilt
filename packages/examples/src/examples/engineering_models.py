"""Scalar engineering models with correct and deliberately reversed laws."""

from typing import TYPE_CHECKING, Annotated

from bilt import Implementation, Interface, Quantity, equation, field, system
from bilt.units.dimensions import CURRENT, DYNAMIC_VISCOSITY, POWER, PRESSURE, RESISTANCE, TEMPERATURE, TIME, VOLTAGE
from bilt.verification import verify_properties
from bilt.verification.properties import Conservation, DifferentialIdentity, NonNegative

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
    rate: Rate = field()
    viscosity: Viscosity = field()
    stress: Stress = field()
    dissipation: Dissipation = field()


@equation
def shear_stress(stress: Stress, viscosity: Viscosity, rate: Rate) -> bool:
    return stress == viscosity * rate


@equation
def reversed_stress(stress: Stress, viscosity: Viscosity, rate: Rate) -> bool:
    return stress == -viscosity * rate


@equation
def dissipated_power(dissipation: Dissipation, stress: Stress, rate: Rate) -> bool:
    return dissipation == stress * rate


def verify_shear(*, incorrect: bool = False) -> PropertyReport:
    """Check the scalar viscosity law and dissipation before numerical solution."""
    model = Implementation(Shear, [reversed_stress if incorrect else shear_stress, dissipated_power])
    return verify_properties(
        model,
        (DifferentialIdentity("stress", "rate", "viscosity", ("viscosity",)), NonNegative("dissipation")),
        independent=frozenset({"rate", "viscosity"}),
        assumptions={"viscosity": "nonnegative"},
        counterexamples=True,
        preview=True,
    )


@system
class ElectricalLink(metaclass=Interface):
    current: Current = field()
    resistance: Resistance = field()
    voltage: Voltage = field()
    supplied: Power = field()
    dissipated: Power = field()


@equation
def ohmic_voltage(voltage: Voltage, current: Current, resistance: Resistance) -> bool:
    return voltage == resistance * current


@equation
def supplied_power(supplied: Power, dissipated: Power) -> bool:
    return supplied == dissipated


@equation
def resistor_power(dissipated: Power, resistance: Resistance, current: Current) -> bool:
    return dissipated == resistance * current**2


@equation
def reversed_supplied_power(supplied: Power, dissipated: Power) -> bool:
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
    delta: TemperatureDifference = field()
    conductance: Conductance = field()
    heat_flow: Power = field()
    received: Power = field()


@equation
def conductive_flow(heat_flow: Power, conductance: Conductance, delta: TemperatureDifference) -> bool:
    return heat_flow == conductance * delta


@equation
def received_heat(received: Power, heat_flow: Power) -> bool:
    return received == heat_flow


@equation
def reversed_received_heat(received: Power, heat_flow: Power) -> bool:
    return received == -heat_flow


def verify_thermal_link(*, incorrect: bool = False) -> PropertyReport:
    """Check heat transfer slope and signed energy balance of a steady link."""
    model = Implementation(ThermalLink, [conductive_flow, reversed_received_heat if incorrect else received_heat])
    return verify_properties(
        model,
        (
            DifferentialIdentity("heat_flow", "delta", "conductance", ("conductance",)),
            Conservation((("heat_flow", 1), ("received", -1))),
        ),
        independent=frozenset({"delta", "conductance"}),
        assumptions={"conductance": "nonnegative"},
        counterexamples=True,
        preview=True,
    )
