"""Same exact Wheatstone reference as test_wheatstone_bridge, without connectors."""

import numpy as np
import pytest
from bilt_proposals import ContinuousUnknown, ProposalNotImplementedError
from examples.wheatstone_matrix import (
    ARM4_MASK,
    GALVANOMETER_MASK,
    INCIDENCE,
    INCIDENCE_VALUES,
    SUPPLY_WEIGHTS,
    WheatstoneMatrix,
    branch,
    matrix_bridge,
    node,
)

from bilt import tensor
from bilt.units import ampere, ohm, volt

REFERENCE_POTENTIAL = [660 / 101, 650 / 101]
REFERENCE_CURRENT = [7 / 202, 33 / 1010, 12 / 505, 13 / 505, 1 / 505]


def bridge_inputs() -> dict:
    return {
        "incidence": INCIDENCE,
        "supply_weights": SUPPLY_WEIGHTS,
        "arm4_mask": ARM4_MASK,
        "galvanometer_mask": GALVANOMETER_MASK,
        "fixed_resistance": tensor([100.0, 200.0, 150.0, 0.0, 50.0], over=branch, unit=ohm),
        "injection": tensor([0.0, 0.0], over=node, unit=ampere),
        "supply_voltage": 10.0 * volt,
    }


def test_incidence_conservation_and_rank() -> None:
    incidence = np.asarray(INCIDENCE_VALUES)
    np.testing.assert_array_equal(incidence.sum(axis=0), np.zeros(5))
    assert np.linalg.matrix_rank(incidence) == 3
    assert np.linalg.matrix_rank(INCIDENCE.values) == 2


def test_forward_matrix_bridge() -> None:
    bridge = WheatstoneMatrix(**bridge_inputs(), arm4_resistance=250.0 * ohm)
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
    bridge = WheatstoneMatrix(**bridge_inputs(), arm4_resistance=300.0 * ohm)
    with matrix_bridge:
        assert float(bridge.galvanometer_current.convert_to(ampere).value) == pytest.approx(0.0, abs=1e-10)


@pytest.mark.xfail(
    raises=ProposalNotImplementedError, reason="ContinuousUnknown and nonlinear coupled inverse solving are proposed"
)
def test_balancing_is_an_inverse_matrix_solve() -> None:
    bridge = WheatstoneMatrix(
        **bridge_inputs(),
        arm4_resistance=ContinuousUnknown(guess=250.0 * ohm),
        galvanometer_current=0.0 * ampere,
    )
    with matrix_bridge:
        assert float(bridge.arm4_resistance.convert_to(ohm).value) == pytest.approx(300.0)
