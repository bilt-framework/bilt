"""Wheatstone bridge expressed as a conservative transformation network.

Unlike examples.circuits, this module does not require connector proposals.
It uses the same named-axis contraction as bilt-stoichiometry.
"""

from typing import Annotated

from bilt import Domain, Implementation, Interface, Quantity, QuantityTensor, dim, equation, field, system, tensor
from bilt.units import UNITLESS
from bilt.units.dimensions import CURRENT, DIMENSIONLESS, RESISTANCE, VOLTAGE

node = dim("node")
branch = dim("branch")

NodeCurrent = Annotated[QuantityTensor, CURRENT, Domain((node,))]
NodeVoltage = Annotated[QuantityTensor, VOLTAGE, Domain((node,))]
BranchCurrent = Annotated[QuantityTensor, CURRENT, Domain((branch,))]
BranchVoltage = Annotated[QuantityTensor, VOLTAGE, Domain((branch,))]
BranchResistance = Annotated[QuantityTensor, RESISTANCE, Domain((branch,))]
BranchWeights = Annotated[QuantityTensor, DIMENSIONLESS, Domain((branch,))]
Incidence = Annotated[QuantityTensor, DIMENSIONLESS, Domain((node, branch))]
Current = Annotated[Quantity, CURRENT, Domain.scalar()]
Voltage = Annotated[Quantity, VOLTAGE, Domain.scalar()]
Resistance = Annotated[Quantity, RESISTANCE, Domain.scalar()]

# Positive incidence denotes current leaving a node. Declare topology by
# branch and named node, then materialize the dense tensor in a fixed order.
NODE_ORDER = ("supply", "left_midpoint", "ground", "right_midpoint")
TOPOLOGY = {
    "upper_left": {"supply": +1, "left_midpoint": -1},
    "lower_left": {"left_midpoint": +1, "ground": -1},
    "upper_right": {"supply": +1, "right_midpoint": -1},
    "lower_right": {"right_midpoint": +1, "ground": -1},
    "galvanometer": {"left_midpoint": +1, "right_midpoint": -1},
}
BRANCH_ORDER = tuple(TOPOLOGY)
INCIDENCE_VALUES = tuple(tuple(column.get(name, 0) for column in TOPOLOGY.values()) for name in NODE_ORDER)

# Supply and ground potentials are fixed. Only the midpoints are free.
FREE_NODE_ORDER = ("left_midpoint", "right_midpoint")
INCIDENCE = tensor(
    [INCIDENCE_VALUES[NODE_ORDER.index(name)] for name in FREE_NODE_ORDER], over=(node, branch), unit=UNITLESS
)
SUPPLY_WEIGHTS = tensor(INCIDENCE_VALUES[NODE_ORDER.index("supply")], over=branch, unit=UNITLESS)
LOWER_RIGHT_MASK = tensor([float(name == "lower_right") for name in BRANCH_ORDER], over=branch, unit=UNITLESS)
GALVANOMETER_MASK = tensor([float(name == "galvanometer") for name in BRANCH_ORDER], over=branch, unit=UNITLESS)


@system
class WheatstoneMatrix(metaclass=Interface):
    """A resistive network using a reduced incidence matrix and boundary potentials."""

    incidence: Incidence = field()
    supply_weights: BranchWeights = field()
    lower_right_mask: BranchWeights = field()
    galvanometer_mask: BranchWeights = field()
    fixed_resistance: BranchResistance = field()
    lower_right_resistance: Annotated[Quantity, RESISTANCE] = field()
    resistance: BranchResistance = field()
    potential: NodeVoltage = field()
    injection: NodeCurrent = field()
    voltage: BranchVoltage = field()
    current: BranchCurrent = field()
    supply_voltage: Annotated[Quantity, VOLTAGE] = field()
    supply_current: Annotated[Quantity, CURRENT] = field()
    galvanometer_current: Annotated[Quantity, CURRENT] = field()


@equation
def current_balance(injection: NodeCurrent, incidence: Incidence, current: BranchCurrent) -> bool:
    """Kirchhoff current law: the stoichiometric-style contraction at free nodes."""
    return injection == (incidence * current).sum(branch)


@equation
def voltage_difference(
    voltage: BranchVoltage,
    incidence: Incidence,
    potential: NodeVoltage,
    supply_weights: BranchWeights,
    supply_voltage: Voltage,
) -> bool:
    """The transpose contraction gives each branch's potential difference."""
    return voltage == (incidence * potential).sum(node) + supply_weights * supply_voltage


@equation
def resistance_values(
    resistance: BranchResistance,
    fixed_resistance: BranchResistance,
    lower_right_mask: BranchWeights,
    lower_right_resistance: Resistance,
) -> bool:
    """Expose the adjustable lower-right arm without partially specified tensor inputs."""
    return resistance == fixed_resistance + lower_right_mask * lower_right_resistance


@equation
def ohms_law(voltage: BranchVoltage, current: BranchCurrent, resistance: BranchResistance) -> bool:
    """The constitutive law is pointwise across all resistive branches."""
    return voltage == current * resistance


@equation
def source_current(supply_current: Current, supply_weights: BranchWeights, current: BranchCurrent) -> bool:
    """Use the same passive sign convention as the connector voltage source."""
    return supply_current == -(supply_weights * current).sum(branch)


@equation
def measured_current(galvanometer_current: Current, galvanometer_mask: BranchWeights, current: BranchCurrent) -> bool:
    """Select the galvanometer branch."""
    return galvanometer_current == (galvanometer_mask * current).sum(branch)


matrix_bridge = Implementation(
    WheatstoneMatrix,
    [current_balance, voltage_difference, resistance_values, ohms_law, source_current, measured_current],
)
