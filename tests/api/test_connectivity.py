"""Engineering models expressed with ordinary tensor equations."""

import typing

import numpy as np
import pytest

from bilt import (
    JAX_BACKEND,
    PYTHON_BACKEND,
    Implementation,
    Interface,
    Tensor,
    axis,
    coordinate_axis,
    domain,
    equation,
    field,
    system,
    tensor,
)
from bilt.core._evaluation_context import EvaluationContext

if typing.TYPE_CHECKING:
    from bilt._backend import Backend

CELL = axis("cell")
OUT = axis("out_cell")
CELL_LABELS = ("first", "middle", "last")
PREDECESSOR = tensor(["first", "first", "middle"], over=CELL)
IDENTITY = tensor(CELL_LABELS, over=OUT)
CellValues = typing.Annotated[Tensor, domain(CELL)]
OutValues = typing.Annotated[Tensor, domain(OUT)]


@system
class Pipe(metaclass=Interface):
    temperature_in: Tensor = field()
    temperature_out: Tensor = field()
    wall: Tensor = field()
    eta: float = field()
    interior: Tensor = field()
    boundary: Tensor = field()
    inlet: float = field()
    outlet: float = field()
    heat: Tensor = field()
    capacity_rate: float = field()


@equation
def connectivity(
    temperature_in: CellValues,
    temperature_out: OutValues,
    interior: CellValues,
    boundary: CellValues,
    inlet: float,
) -> bool:
    return temperature_in == interior * temperature_out.sel(OUT, PREDECESSOR) + boundary * inlet


@equation
def cell_physics(temperature_in: CellValues, temperature_out: OutValues, wall: OutValues, eta: float) -> bool:
    return temperature_out == temperature_in.sel(CELL, IDENTITY) + eta * (wall - temperature_in.sel(CELL, IDENTITY))


@equation
def heat_transfer(
    heat: CellValues, temperature_in: CellValues, wall: OutValues, eta: float, capacity_rate: float
) -> bool:
    return heat == capacity_rate * eta * (wall.sel(OUT, tensor(CELL_LABELS, over=CELL)) - temperature_in)


@equation
def outlet_boundary(outlet: float, inlet: float, heat: CellValues, capacity_rate: float) -> bool:
    return outlet == inlet + heat.sum(CELL) / capacity_rate


class PipeBoundaries(typing.TypedDict, total=False):
    inlet: float
    outlet: float


@pytest.mark.parametrize("backend", (PYTHON_BACKEND, JAX_BACKEND), ids=("python", "jax"))
@pytest.mark.parametrize("reverse", (False, True), ids=("forward", "inverse"))
def test_native_pipe(backend: Backend, reverse: bool) -> None:
    """The boundary mask is explicit; no dense connectivity matrices are supplied."""
    with (
        EvaluationContext() as evaluation,
        backend,
        Implementation(Pipe, [connectivity, cell_physics, heat_transfer, outlet_boundary]),
    ):
        evaluation.domains.bind(coordinate_axis(CELL, CELL_LABELS))
        evaluation.domains.bind(coordinate_axis(OUT, CELL_LABELS))
        boundaries: PipeBoundaries = {"outlet": 348.8} if reverse else {"inlet": 300.0}
        result = Pipe(
            **boundaries,
            wall=tensor([400.0, 400.0, 400.0], over=OUT),
            interior=tensor([0.0, 1.0, 1.0], over=CELL),
            boundary=tensor([1.0, 0.0, 0.0], over=CELL),
            eta=0.2,
            capacity_rate=100.0,
        )
        np.testing.assert_allclose(result.temperature_in.values, [300.0, 320.0, 336.0], rtol=1e-5)
        np.testing.assert_allclose(result.temperature_out.values, [320.0, 336.0, 348.8], rtol=1e-5)
        np.testing.assert_allclose(result.heat.values, [2000.0, 1600.0, 1280.0], rtol=1e-5)
        assert result.inlet == pytest.approx(300.0, rel=1e-5)
        assert result.outlet == pytest.approx(348.8, rel=1e-5)
        assert np.sum(result.heat.values) == pytest.approx(100.0 * (result.outlet - result.inlet), rel=1e-5)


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
    return lower_right_voltage == lower_right_resistance * lower_right_current


@equation
def adjustable_current(current: BranchValues, lower_right_current: Scalar) -> bool:
    return lower_right_current == current.sel(BRANCH, "lower_right")


@equation
def bridge_measurement(current: BranchValues, galvanometer_current: Scalar) -> bool:
    return galvanometer_current == current.sel(BRANCH, "galvanometer")


@equation
def current_balance(injection: NodeValues, current: BranchValues) -> bool:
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


class BridgeBoundaries(typing.TypedDict, total=False):
    lower_right_resistance: float
    galvanometer_current: float


@pytest.mark.parametrize("backend", (PYTHON_BACKEND, JAX_BACKEND), ids=("python", "jax"))
@pytest.mark.parametrize("mode", ("unbalanced", "balanced", "inverse"))
def test_wheatstone_bridge(backend: Backend, mode: str) -> None:
    boundaries: BridgeBoundaries = (
        {"galvanometer_current": 0.0}
        if mode == "inverse"
        else {"lower_right_resistance": 250.0 if mode == "unbalanced" else 300.0}
    )
    with (
        backend,
        Implementation(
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
        ),
    ):
        bridge = WheatstoneBridge(
            **boundaries,
            fixed_resistance=tensor(
                {
                    "upper_left": 100.0,
                    "lower_left": 200.0,
                    "upper_right": 150.0,
                    "lower_right": 0.0,
                    "galvanometer": 50.0,
                },
                over=BRANCH,
            ),
            adjustable_mask=tensor(
                {
                    "upper_left": 0.0,
                    "lower_left": 0.0,
                    "upper_right": 0.0,
                    "lower_right": 1.0,
                    "galvanometer": 0.0,
                },
                over=BRANCH,
            ),
            terminal_mask=tensor(
                {"supply": 1.0, "left_midpoint": 0.0, "right_midpoint": 0.0, "ground": 1.0}, over=NODE
            ),
            interior_mask=tensor(
                {"supply": 0.0, "left_midpoint": 1.0, "right_midpoint": 1.0, "ground": 0.0}, over=NODE
            ),
            terminal_potential=tensor(
                {"supply": 10.0, "left_midpoint": 0.0, "right_midpoint": 0.0, "ground": 0.0}, over=NODE
            ),
        )
        if mode != "unbalanced":
            expected_potential = [10.0, 20 / 3, 20 / 3, 0.0]
            expected_current = [1 / 30, 1 / 30, 1 / 45, 1 / 45, 0.0]
            supplied = 1 / 18
        else:
            expected_potential = [10.0, 660 / 101, 650 / 101, 0.0]
            expected_current = [7 / 202, 33 / 1010, 12 / 505, 13 / 505, 1 / 505]
            supplied = 59 / 1010
        # Query the unknown resistance first in inverse mode; it must be derived
        # from the same equations and the specified galvanometer current.
        assert bridge.lower_right_resistance == pytest.approx(250.0 if mode == "unbalanced" else 300.0, rel=1e-6)
        assert bridge.galvanometer_current == pytest.approx(expected_current[-1], abs=1e-7)
        np.testing.assert_allclose(bridge.potential.values, expected_potential, atol=1e-7)
        np.testing.assert_allclose(bridge.current.values, expected_current, atol=1e-7)
        np.testing.assert_allclose(bridge.injection.values, [supplied, 0.0, 0.0, -supplied], atol=1e-7)
        assert np.sum(bridge.injection.values) == pytest.approx(0.0, abs=1e-7)


SPECIES = axis("species")
REACTION = axis("reaction")


@system
class Chemistry(metaclass=Interface):
    coefficients: Tensor = field()
    extent: Tensor = field()
    changes: Tensor = field()


@equation
def species_balance(changes: Tensor, coefficients: Tensor, extent: Tensor) -> bool:
    return changes == (coefficients * extent).sum(REACTION)


def test_weighted_chemistry_contraction() -> None:
    with Implementation(Chemistry, [species_balance]):
        result = Chemistry(
            coefficients=tensor([[-2.0], [2.0], [1.0]], over=(SPECIES, REACTION)),
            extent=tensor([5.0], over=REACTION),
        )
        np.testing.assert_allclose(result.changes.values, [-10.0, 10.0, 5.0])
        np.testing.assert_allclose(np.array([[2.0, 2.0, 0.0], [1.0, 0.0, 2.0]]) @ result.changes.values, [0.0, 0.0])
