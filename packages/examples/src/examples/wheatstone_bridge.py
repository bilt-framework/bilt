"""Wheatstone bridge using named branch topology and ordinary equations."""

import typing

from bilt import Implementation, Interface, Tensor, axis, domain, equation, field, system, tensor

NODE = axis("node")
BRANCH = axis("branch")
NodeValues = typing.Annotated[Tensor, domain(NODE)]
BranchValues = typing.Annotated[Tensor, domain(BRANCH)]
Scalar = typing.Annotated[float, domain()]

START = tensor(
    {
        "upper_left": "supply",
        "lower_left": "left_midpoint",
        "upper_right": "supply",
        "lower_right": "right_midpoint",
        "galvanometer": "left_midpoint",
    },
    over=BRANCH,
)
END = tensor(
    {
        "galvanometer": "right_midpoint",
        "lower_right": "ground",
        "upper_right": "right_midpoint",
        "lower_left": "ground",
        "upper_left": "left_midpoint",
    },
    over=BRANCH,
)


@system
class WheatstoneBridge(metaclass=Interface):
    """A resistive bridge with a single adjustable arm."""
    potential: Tensor = field()
    injection: Tensor = field()
    voltage: Tensor = field()
    fixed_resistance: Tensor = field()
    adjustable_mask: Tensor = field()
    lower_right_resistance: float = field()
    lower_right_voltage: float = field()
    lower_right_current: float = field()
    galvanometer_current: float = field()
    current: Tensor = field()
    terminal_mask: Tensor = field()
    interior_mask: Tensor = field()
    terminal_potential: Tensor = field()


@equation
def voltage_difference(potential: NodeValues, voltage: BranchValues) -> bool:
    """Compute branch potential differences from their named endpoints."""
    return voltage == potential.sel(NODE, START) - potential.sel(NODE, END)


@equation
def ohms_law(
    voltage: BranchValues,
    fixed_resistance: BranchValues,
    current: BranchValues,
    adjustable_mask: BranchValues,
    lower_right_voltage: Scalar,
) -> bool:
    """Use Ohm's law on fixed branches and the adjustable branch's voltage on its own row."""
    return voltage == fixed_resistance * current + adjustable_mask * lower_right_voltage


@equation
def adjustable_branch(lower_right_voltage: Scalar, lower_right_resistance: Scalar, lower_right_current: Scalar) -> bool:
    """Apply Ohm's law to the adjustable arm."""
    return lower_right_voltage == lower_right_resistance * lower_right_current


@equation
def adjustable_current(current: BranchValues, lower_right_current: Scalar) -> bool:
    """Expose the current in the adjustable branch."""
    return lower_right_current == current.sel(BRANCH, "lower_right")


@equation
def bridge_measurement(current: BranchValues, galvanometer_current: Scalar) -> bool:
    """Expose the galvanometer current."""
    return galvanometer_current == current.sel(BRANCH, "galvanometer")


@equation
def current_balance(injection: NodeValues, current: BranchValues) -> bool:
    """Accumulate outgoing minus incoming branch currents."""
    return injection == current.sum(BRANCH, group_by=START, into=NODE) - current.sum(BRANCH, group_by=END, into=NODE)


@equation
def terminal_conditions(
    potential: NodeValues,
    injection: NodeValues,
    terminal_mask: NodeValues,
    interior_mask: NodeValues,
    terminal_potential: NodeValues,
) -> bool:
    """At terminals fix potential; at interior nodes impose zero injection."""
    # Dimensionless numerical example; in a unit-bearing model the voltage
    # residual must be scaled by a nonzero conductance at the terminals.
    return terminal_mask * (potential - terminal_potential) + interior_mask * injection == 0.0

bridge_implementation = Implementation(
    WheatstoneBridge,
    [
        voltage_difference,
        ohms_law,
        current_balance,
        terminal_conditions,
        adjustable_branch,
        adjustable_current,
        bridge_measurement,
    ],
)
