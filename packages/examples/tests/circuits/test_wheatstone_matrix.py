"""Same exact Wheatstone reference as test_wheatstone_bridge, without connectors."""

import numpy as np
import pytest
from bilt_proposals import ContinuousUnknown, ProposalNotImplementedError
from examples.wheatstone_matrix import (
    BRANCH_ORDER,
    FREE_NODE_ORDER,
    GALVANOMETER_MASK,
    INCIDENCE,
    INCIDENCE_VALUES,
    LOWER_RIGHT_MASK,
    NODE_ORDER,
    SUPPLY_WEIGHTS,
    TOPOLOGY,
    WheatstoneMatrix,
    branch,
    matrix_bridge,
    node,
)

from bilt import Quantity, tensor
from bilt.units import ampere, ohm, volt

REFERENCE_POTENTIAL = [660 / 101, 650 / 101]
REFERENCE_CURRENT = [7 / 202, 33 / 1010, 12 / 505, 13 / 505, 1 / 505]


def make_bridge(resistance: Quantity, *, target: Quantity | None = None) -> WheatstoneMatrix:
    resistances = {"upper_left": 100.0, "lower_left": 200.0, "upper_right": 150.0, "galvanometer": 50.0}
    fixed = tensor([resistances.get(name, 0.0) for name in BRANCH_ORDER], over=branch, unit=ohm)
    injection = tensor([0.0 for _ in FREE_NODE_ORDER], over=node, unit=ampere)
    if target is None:
        return WheatstoneMatrix(
            incidence=INCIDENCE,
            supply_weights=SUPPLY_WEIGHTS,
            lower_right_mask=LOWER_RIGHT_MASK,
            galvanometer_mask=GALVANOMETER_MASK,
            fixed_resistance=fixed,
            injection=injection,
            supply_voltage=10.0 * volt,
            lower_right_resistance=resistance,
        )
    return WheatstoneMatrix(
        incidence=INCIDENCE,
        supply_weights=SUPPLY_WEIGHTS,
        lower_right_mask=LOWER_RIGHT_MASK,
        galvanometer_mask=GALVANOMETER_MASK,
        fixed_resistance=fixed,
        injection=injection,
        supply_voltage=10.0 * volt,
        lower_right_resistance=resistance,
        galvanometer_current=target,
    )


def test_incidence_conservation_and_rank() -> None:
    incidence = np.asarray(INCIDENCE_VALUES)
    assert all(set(column) <= set(NODE_ORDER) for column in TOPOLOGY.values())
    assert all(sorted(column.values()) == [-1, 1] for column in TOPOLOGY.values())
    np.testing.assert_array_equal(
        incidence, [[1, 0, 1, 0, 0], [-1, 1, 0, 0, 1], [0, -1, 0, -1, 0], [0, 0, -1, 1, -1]]
    )
    np.testing.assert_array_equal(incidence.sum(axis=0), np.zeros(5))
    assert np.linalg.matrix_rank(incidence) == len(NODE_ORDER) - 1
    assert np.linalg.matrix_rank(INCIDENCE.values) == len(FREE_NODE_ORDER)


def test_forward_matrix_bridge() -> None:
    bridge = make_bridge(250.0 * ohm)
    with matrix_bridge:
        potential = bridge.potential.convert_to(volt).values
        current = bridge.current.convert_to(ampere).values
        voltage = bridge.voltage.convert_to(volt).values
        assert float(bridge.galvanometer_current.convert_to(ampere).value) == pytest.approx(1 / 505)
        assert float(bridge.supply_current.convert_to(ampere).value) == pytest.approx(-59 / 1010)
    np.testing.assert_allclose(potential, REFERENCE_POTENTIAL, atol=1e-10)
    np.testing.assert_allclose(current, REFERENCE_CURRENT, atol=1e-10)
    # Check all four nodes, including the two fixed-potential boundaries.
    full_incidence = np.asarray(INCIDENCE_VALUES)
    full_potential = np.array([10.0, potential[0], 0.0, potential[1]])
    np.testing.assert_allclose(full_incidence.T @ full_potential, voltage, atol=1e-10)
    np.testing.assert_allclose(full_incidence @ current, [59 / 1010, 0.0, -59 / 1010, 0.0], atol=1e-10)
    np.testing.assert_allclose(voltage, current * np.array([100, 200, 150, 250, 50]), atol=1e-10)


def test_balanced_bridge_forward() -> None:
    bridge = make_bridge(300.0 * ohm)
    with matrix_bridge:
        assert float(bridge.galvanometer_current.convert_to(ampere).value) == pytest.approx(0.0, abs=1e-10)


@pytest.mark.xfail(
    raises=ProposalNotImplementedError, reason="ContinuousUnknown and nonlinear coupled inverse solving are proposed"
)
def test_balancing_is_an_inverse_matrix_solve() -> None:
    bridge = make_bridge(ContinuousUnknown(guess=250.0 * ohm), target=0.0 * ampere)
    with matrix_bridge:
        assert float(bridge.lower_right_resistance.convert_to(ohm).value) == pytest.approx(300.0)
