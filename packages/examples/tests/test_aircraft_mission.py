import typing

import numpy as np
import pytest
from examples.aircraft_mission import EXIT, SEGMENT, SEGMENTS, AircraftMission, mission_implementation

from bilt import JAX_BACKEND, PYTHON_BACKEND, coordinate_axis, tensor
from bilt.core._evaluation_context import EvaluationContext

if typing.TYPE_CHECKING:
    from bilt._backend import Backend


class MissionBoundaries(typing.TypedDict, total=False):
    initial_mass: float
    final_mass: float


@pytest.mark.parametrize("backend", (PYTHON_BACKEND, JAX_BACKEND), ids=("python", "jax"))
@pytest.mark.parametrize("inverse", (False, True))
def test_mission_mass(backend: Backend, inverse: bool) -> None:
    boundaries: MissionBoundaries = {"final_mass": 8464.5} if inverse else {"initial_mass": 10_000.0}
    with EvaluationContext() as evaluation, backend, mission_implementation:
        evaluation.domains.bind(coordinate_axis(SEGMENT, SEGMENTS))
        evaluation.domains.bind(coordinate_axis(EXIT, SEGMENTS))
        model = AircraftMission(
            **boundaries,
            burn_fraction=tensor({"climb": 0.05, "cruise": 0.1, "descent": 0.01}, over=EXIT),
            interior=tensor({"climb": 0.0, "cruise": 1.0, "descent": 1.0}, over=SEGMENT),
            boundary=tensor({"climb": 1.0, "cruise": 0.0, "descent": 0.0}, over=SEGMENT),
        )
        expected_out = [9500.0, 8550.0, 8464.5]
        # Match the same landing mass in the inverse case.
        np.testing.assert_allclose(model.mass_out.values, expected_out, rtol=1e-6)
        np.testing.assert_allclose(model.fuel_burn.values, [500.0, 950.0, 85.5], rtol=1e-6)
        assert model.initial_mass == pytest.approx(10_000.0, rel=1e-6)
        assert model.final_mass == pytest.approx(8464.5, rel=1e-6)
