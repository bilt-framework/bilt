import typing

import numpy as np
import pytest
from examples.heat_conduction import FACE, NODE, HeatConduction, conduction_implementation

from bilt import JAX_BACKEND, PYTHON_BACKEND, tensor

if typing.TYPE_CHECKING:
    from bilt._backend import Backend


@pytest.mark.parametrize("backend", (PYTHON_BACKEND, JAX_BACKEND), ids=("python", "jax"))
@pytest.mark.parametrize("generation", (0.0, 30.0))
def test_steady_rod(backend: Backend, generation: float) -> None:
    with backend, conduction_implementation:
        rod = HeatConduction(
            conductance=tensor({"left_face": 10.0, "middle_face": 10.0, "right_face": 10.0}, over=FACE),
            source=tensor({"left": 0.0, "first": generation, "second": generation, "right": 0.0}, over=NODE),
            fixed=tensor({"left": 1.0, "first": 0.0, "second": 0.0, "right": 1.0}, over=NODE),
            free=tensor({"left": 0.0, "first": 1.0, "second": 1.0, "right": 0.0}, over=NODE),
            boundary_temperature=tensor({"left": 400.0, "first": 0.0, "second": 0.0, "right": 300.0}, over=NODE),
        )
        extra = generation / 10.0
        expected = [400.0, 1100.0 / 3.0 + extra, 1000.0 / 3.0 + extra, 300.0]
        np.testing.assert_allclose(rod.temperature.values, expected, rtol=1e-6)
        flux = np.asarray(rod.heat_flux.values)
        np.testing.assert_allclose(flux, [1000.0 / 3.0 - generation, 1000.0 / 3.0, 1000.0 / 3.0 + generation], atol=1e-3)
        assert flux[-1] - flux[0] == pytest.approx(2 * generation, abs=1e-3)
