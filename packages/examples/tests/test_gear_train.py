import typing

import numpy as np
import pytest
from examples.gear_train import MESH, SHAFT, GearTrain, gear_train_implementation

from bilt import JAX_BACKEND, PYTHON_BACKEND, tensor

if typing.TYPE_CHECKING:
    from bilt._backend import Backend


@pytest.mark.parametrize("backend", (PYTHON_BACKEND, JAX_BACKEND), ids=("python", "jax"))
def test_ideal_gears(backend: Backend) -> None:
    with backend, gear_train_implementation:
        model = GearTrain(
            ratio=tensor({"first_mesh": -0.5, "second_mesh": -0.4}, over=MESH),
            drive_boundary=tensor({"input": 100.0, "intermediate": 0.0, "output": 0.0}, over=SHAFT),
            load_boundary=tensor({"input": 0.0, "intermediate": 0.0, "output": 10.0}, over=SHAFT),
        )
        np.testing.assert_allclose(model.speed.values, [100.0, -50.0, 20.0], rtol=1e-6)
        np.testing.assert_allclose(model.torque.values, [2.0, -4.0, 10.0], rtol=1e-6)
        np.testing.assert_allclose(model.power.values, [200.0, 200.0, 200.0], rtol=1e-6)
