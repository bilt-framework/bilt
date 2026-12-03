"""Dimensioned, independently specified physical cases for conservation planning."""

# ruff: noqa: INP001 - benchmark fixtures, not an installed package

import dataclasses
import typing
from typing import Annotated

from bilt import Implementation, Interface, Quantity, equation, field, system
from bilt.units import ampere, fraction, kilogram, meter, mole, newton, second, volt, watt
from bilt.units.dimensions import AMOUNT, CURRENT, DIMENSIONLESS, FORCE, LENGTH, MASS, POWER, TIME, VOLTAGE

if typing.TYPE_CHECKING:
    from collections.abc import Callable

Power = Annotated[Quantity, POWER]
Efficiency = Annotated[Quantity, DIMENSIONLESS]
Voltage = Annotated[Quantity, VOLTAGE]
Current = Annotated[Quantity, CURRENT]
Torque = Annotated[Quantity, FORCE * LENGTH]
AngularVelocity = Annotated[Quantity, TIME**-1]
MotorConstant = Annotated[Quantity, VOLTAGE * TIME]
MassFlow = Annotated[Quantity, MASS / TIME]
MolarFlow = Annotated[Quantity, AMOUNT / TIME]


@system
class Converter(metaclass=Interface):
    """Split input power into useful work and heat."""

    power_in: Power = field()
    efficiency: Efficiency = field()
    power_out: Power = field()
    heat: Power = field()


@equation
def electric(power_in: Power, efficiency: Efficiency, power_out: Power) -> bool:
    """Calculate useful power from converter efficiency."""
    return power_out == power_in * efficiency


@equation
def thermal(power_in: Power, efficiency: Efficiency, heat: Power) -> bool:
    """Calculate the remaining power as heat."""
    return heat == power_in * (1.0 * fraction - efficiency)


@system
class Motor(metaclass=Interface):
    """An ideal electrical-to-rotational gyrator."""

    voltage: Voltage = field()
    current: Current = field()
    torque: Torque = field()
    angular_velocity: AngularVelocity = field()
    motor_constant: MotorConstant = field()
    unused_voltage: Voltage = field()


@equation
def back_emf(voltage: Voltage, motor_constant: MotorConstant, angular_velocity: AngularVelocity) -> bool:
    """Relate rotational speed to electrical potential."""
    return voltage == motor_constant * angular_velocity


@equation
def motor_torque(torque: Torque, motor_constant: MotorConstant, current: Current) -> bool:
    """Relate current to torque."""
    return torque == motor_constant * current


@system
class ParallelJunction(metaclass=Interface):
    """An ideal common-voltage junction with two branches."""

    voltage: Voltage = field()
    source_current: Current = field()
    first_current: Current = field()
    second_current: Current = field()
    source_power: Power = field()
    first_power: Power = field()
    second_power: Power = field()


@equation
def current_balance(source_current: Current, first_current: Current, second_current: Current) -> bool:
    """Conserve current at the junction."""
    return source_current == first_current + second_current


@equation
def source_power_product(voltage: Voltage, source_current: Current, source_power: Power) -> bool:
    """Calculate the supplied electrical power."""
    return source_power == voltage * source_current


@equation
def first_power_product(voltage: Voltage, first_current: Current, first_power: Power) -> bool:
    """Calculate the first branch power."""
    return first_power == voltage * first_current


@equation
def second_power_product(voltage: Voltage, second_current: Current, second_power: Power) -> bool:
    """Calculate the second branch power."""
    return second_power == voltage * second_current


@system
class HeatExchanger(metaclass=Interface):
    """Steady adiabatic exchanger with specified transferred heat rate."""

    hot_in: Power = field()
    hot_out: Power = field()
    cold_in: Power = field()
    cold_out: Power = field()


@equation
def hot_balance(hot_in: Power, hot_out: Power, transferred: Power) -> bool:
    """Account for heat removed from the hot stream."""
    return hot_out == hot_in - transferred


@equation
def cold_balance(cold_in: Power, cold_out: Power, transferred: Power) -> bool:
    """Account for heat added to the cold stream."""
    return cold_out == cold_in + transferred


@system
class BranchedFlow(metaclass=Interface):
    """A split stream, a fractional leak in one branch and recombination."""

    inlet: MassFlow = field()
    branch_a: MassFlow = field()
    branch_b: MassFlow = field()
    leak: MassFlow = field()
    outlet: MassFlow = field()
    split: Efficiency = field()
    leak_fraction: Efficiency = field()


@equation
def split_a(inlet: MassFlow, branch_a: MassFlow, split: Efficiency) -> bool:
    """Allocate the first branch its specified fraction."""
    return branch_a == inlet * split


@equation
def split_b(inlet: MassFlow, branch_b: MassFlow, split: Efficiency) -> bool:
    """Allocate the remaining flow to the second branch."""
    return branch_b == inlet * (1.0 * fraction - split)


@equation
def leak_rate(branch_b: MassFlow, leak: MassFlow, leak_fraction: Efficiency) -> bool:
    """Remove a fraction of the second branch flow."""
    return leak == branch_b * leak_fraction


@equation
def recombine(branch_a: MassFlow, branch_b: MassFlow, leak: MassFlow, outlet: MassFlow) -> bool:
    """Conserve mass through recombination and leakage."""
    return outlet == branch_a + branch_b - leak


@system
class WaterReactor(metaclass=Interface):
    """Steady 2 H2 + O2 -> 2 H2O with a specified reaction extent rate."""

    hydrogen_in: MolarFlow = field()
    oxygen_in: MolarFlow = field()
    water_in: MolarFlow = field()
    hydrogen_out: MolarFlow = field()
    oxygen_out: MolarFlow = field()
    water_out: MolarFlow = field()


@equation
def hydrogen_balance(hydrogen_in: MolarFlow, hydrogen_out: MolarFlow, extent: MolarFlow) -> bool:
    """Consume two moles of hydrogen per mole of reaction extent."""
    return hydrogen_out == hydrogen_in - 2 * extent


@equation
def oxygen_balance(oxygen_in: MolarFlow, oxygen_out: MolarFlow, extent: MolarFlow) -> bool:
    """Consume one mole of oxygen per mole of reaction extent."""
    return oxygen_out == oxygen_in - extent


@equation
def water_balance(water_in: MolarFlow, water_out: MolarFlow, extent: MolarFlow) -> bool:
    """Produce two moles of water per mole of reaction extent."""
    return water_out == water_in + 2 * extent


@dataclasses.dataclass(frozen=True)
class ConservationCase:
    """Known operating point and one acausal choice of fixed and requested ports."""

    name: str
    build: Callable[[], Implementation]
    reference: dict[str, object]
    supplied: tuple[str, ...]
    output: str

    @property
    def inputs(self) -> dict[str, object]:
        """Select the supplied fields from the independent operating point."""
        return {name: self.reference[name] for name in self.supplied}


def _converter() -> Implementation:
    return Implementation(Converter, [electric, thermal])


def _motor() -> Implementation:
    return Implementation(Motor, [back_emf, motor_torque])


def _junction() -> Implementation:
    return Implementation(
        ParallelJunction, [current_balance, source_power_product, first_power_product, second_power_product]
    )


def _exchanger() -> Implementation:
    return Implementation(HeatExchanger, [hot_balance, cold_balance])


def _branch() -> Implementation:
    return Implementation(BranchedFlow, [split_a, split_b, leak_rate, recombine])


def _reactor() -> Implementation:
    return Implementation(WaterReactor, [hydrogen_balance, oxygen_balance, water_balance])


def conservation_cases() -> tuple[ConservationCase, ...]:
    """Return two different input boundaries per physical system.

    Values are hand-calculated from power, current, mass and atom balances,
    not generated by a Bilt solve. Both directions use the same operating
    point so the comparison changes the request, not the underlying physics.
    """
    converter: dict[str, object] = {
        "power_in": 100.0 * watt,
        "power_out": 80.0 * watt,
        "heat": 20.0 * watt,
        "efficiency": 0.8 * fraction,
    }
    motor: dict[str, object] = {
        "voltage": 8.0 * volt,
        "current": 3.0 * ampere,
        "torque": 6.0 * (newton * meter),
        "angular_velocity": 4.0 * (fraction / second),
        "motor_constant": 2.0 * (volt * second),
    }
    junction: dict[str, object] = {
        "voltage": 12.0 * volt,
        "source_current": 5.0 * ampere,
        "first_current": 2.0 * ampere,
        "second_current": 3.0 * ampere,
        "source_power": 60.0 * watt,
        "first_power": 24.0 * watt,
        "second_power": 36.0 * watt,
    }
    exchanger: dict[str, object] = {
        "hot_in": 150.0 * watt,
        "hot_out": 100.0 * watt,
        "cold_in": 40.0 * watt,
        "cold_out": 90.0 * watt,
        "transferred": 50.0 * watt,
    }
    flow = kilogram / second
    branched: dict[str, object] = {
        "inlet": 20.0 * flow,
        "branch_a": 5.0 * flow,
        "branch_b": 15.0 * flow,
        "leak": 3.0 * flow,
        "outlet": 17.0 * flow,
        "split": 0.25 * fraction,
        "leak_fraction": 0.2 * fraction,
    }
    molar = mole / second
    reactor: dict[str, object] = {
        "hydrogen_in": 10.0 * molar,
        "oxygen_in": 5.0 * molar,
        "water_in": 1.0 * molar,
        "hydrogen_out": 6.0 * molar,
        "oxygen_out": 3.0 * molar,
        "water_out": 5.0 * molar,
        "extent": 2.0 * molar,
    }
    return (
        ConservationCase("converter-forward", _converter, converter, ("power_in", "efficiency"), "power_out"),
        ConservationCase("converter-reverse", _converter, converter, ("power_out", "efficiency"), "power_in"),
        ConservationCase("motor-forward", _motor, motor, ("motor_constant", "current", "angular_velocity"), "torque"),
        ConservationCase("motor-reverse", _motor, motor, ("motor_constant", "voltage", "torque"), "current"),
        ConservationCase(
            "junction-forward", _junction, junction, ("voltage", "first_current", "second_current"), "source_current"
        ),
        ConservationCase(
            "junction-reverse", _junction, junction, ("voltage", "source_current", "first_current"), "second_current"
        ),
        ConservationCase("exchanger-forward", _exchanger, exchanger, ("hot_in", "cold_in", "transferred"), "hot_out"),
        ConservationCase("exchanger-reverse", _exchanger, exchanger, ("hot_in", "hot_out", "cold_out"), "cold_in"),
        ConservationCase("branch-forward", _branch, branched, ("inlet", "split", "leak_fraction"), "branch_a"),
        ConservationCase("branch-reverse", _branch, branched, ("branch_a", "split", "leak_fraction"), "inlet"),
        ConservationCase(
            "reactor-forward", _reactor, reactor, ("hydrogen_in", "oxygen_in", "water_in", "extent"), "water_out"
        ),
        ConservationCase(
            "reactor-reverse", _reactor, reactor, ("hydrogen_in", "oxygen_in", "water_in", "water_out"), "hydrogen_out"
        ),
    )
