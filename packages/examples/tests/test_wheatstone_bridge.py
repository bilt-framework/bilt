import typing

import numpy as np
import pytest
from examples.wheatstone_bridge import BRANCH, NODE, WheatstoneBridge, bridge_implementation

from bilt import JAX_BACKEND, PYTHON_BACKEND, tensor

if typing.TYPE_CHECKING:
    from bilt._backend import Backend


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
    with backend, bridge_implementation:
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
        np.testing.assert_allclose(bridge.potential.values, expected_potential, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(bridge.current.values, expected_current, atol=1e-7)
        np.testing.assert_allclose(bridge.injection.values, [supplied, 0.0, 0.0, -supplied], atol=1e-7)
        assert np.sum(np.asarray(bridge.injection.values)) == pytest.approx(0.0, abs=1e-7)
