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

# Positive incidence denotes current leaving a node. Branches follow the
# existing connector example: A->B, B->C, A->D, D->C, B->D.
NODE_ORDER = ("A", "B", "C", "D")
BRANCH_ORDER = ("arm1", "arm2", "arm3", "arm4", "galvanometer")
INCIDENCE_VALUES = (
    (1, 0, 1, 0, 0),
    (-1, 1, 0, 0, 1),
    (0, -1, 0, -1, 0),
    (0, 0, -1, 1, -1),
)
# A is held at supply_voltage and C at zero. Only B and D are free.
FREE_NODE_ORDER = ("B", "D")
INCIDENCE = tensor([INCIDENCE_VALUES[1], INCIDENCE_VALUES[3]], over=(node, branch), unit=UNITLESS)
SUPPLY_WEIGHTS = tensor(INCIDENCE_VALUES[0], over=branch, unit=UNITLESS)
ARM4_MASK = tensor([0.0, 0.0, 0.0, 1.0, 0.0], over=branch, unit=UNITLESS)
GALVANOMETER_MASK = tensor([0.0, 0.0, 0.0, 0.0, 1.0], over=branch, unit=UNITLESS)


@system
class WheatstoneMatrix(metaclass=Interface):
    """A resistive network using a reduced incidence matrix and boundary potentials."""

    incidence: Incidence = field()
    supply_weights: BranchWeights = field()
    arm4_mask: BranchWeights = field()
    galvanometer_mask: BranchWeights = field()
    fixed_resistance: BranchResistance = field()
    arm4_resistance: Resistance = field()
    resistance: BranchResistance = field()
    potential: NodeVoltage = field()
    injection: NodeCurrent = field()
    voltage: BranchVoltage = field()
    current: BranchCurrent = field()
    supply_voltage: Voltage = field()
    supply_current: Current = field()
    galvanometer_current: Current = field()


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
    arm4_mask: BranchWeights,
    arm4_resistance: Resistance,
) -> bool:
    """Expose the adjustable fourth arm without partially specified tensor inputs."""
    return resistance == fixed_resistance + arm4_mask * arm4_resistance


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
