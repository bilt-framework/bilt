import typing

import numpy as np
import pytest
from examples.lifting_line import MODE, STATION, LiftingLine, lifting_line_implementation

from bilt import JAX_BACKEND, PYTHON_BACKEND, coordinate_axis, tensor
from bilt.core._evaluation_context import EvaluationContext

if typing.TYPE_CHECKING:
    from bilt._backend import Backend


@pytest.mark.parametrize("backend", (PYTHON_BACKEND, JAX_BACKEND), ids=("python", "jax"))
@pytest.mark.parametrize("elliptic", (True, False), ids=("elliptic", "rectangular"))
def test_lifting_line(backend: Backend, elliptic: bool) -> None:
    span = 10.0
    centre_chord = 2.0
    theta = np.arange(1, 4) * np.pi / 4.0
    mode = np.arange(1, 4)
    chord = centre_chord * np.sin(theta) if elliptic else np.full(3, centre_chord)
    aspect_ratio = 4 * span / (np.pi * centre_chord) if elliptic else span / centre_chord
    sine = np.sin(theta[:, None] * mode[None, :])
    profile = 4 * span * sine / (2 * np.pi * chord[:, None])
    induced = sine * mode[None, :] / np.sin(theta[:, None])
    angle = np.full(3, 0.1)
    # Independent reference only: solve the collocation matrix outside Bilt for comparison.
    expected = np.linalg.solve(profile + induced, angle)
    if elliptic:
        np.testing.assert_allclose(expected, [0.1 / (4 * span / (2 * np.pi * centre_chord) + 1), 0, 0], atol=1e-10)
    with EvaluationContext() as evaluation, backend, lifting_line_implementation:
        evaluation.domains.bind(coordinate_axis(STATION, ("left", "centre", "right")))
        evaluation.domains.bind(coordinate_axis(MODE, (1, 2, 3)))
        wing = LiftingLine(
            profile_kernel=tensor(profile, over=(STATION, MODE)),
            induced_kernel=tensor(induced, over=(STATION, MODE)),
            geometric_angle=tensor(angle, over=STATION),
            mode_number=tensor(mode, over=MODE),
            aspect_ratio=aspect_ratio,
        )
        actual = np.asarray(wing.coefficient.values)
        np.testing.assert_allclose(actual, expected, atol=1e-7)
        np.testing.assert_allclose((profile + induced) @ actual, angle, atol=1e-6)
        assert wing.lift_coefficient == pytest.approx(np.pi * aspect_ratio * expected[0], rel=1e-6)
        assert wing.induced_drag_coefficient == pytest.approx(np.pi * aspect_ratio * np.dot(mode, expected**2), rel=1e-6)
