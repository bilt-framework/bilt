"""Analytical validation of the energy-derived preview rod on both backends."""

import typing

import numpy as np
import pytest
from examples.elastic_rod import ELEMENT, NODE, elastic_rod, fixed_end_rod

from bilt import JAX_BACKEND, PYTHON_BACKEND, coordinate_axis
from bilt.units.units import joule, meter

if typing.TYPE_CHECKING:
    from bilt._backend._base_backend import Backend


@pytest.mark.parametrize("backend", (PYTHON_BACKEND, JAX_BACKEND), ids=("python", "jax"))
def test_fixed_end_rod_at_multiple_resolutions(backend: Backend) -> None:
    # Reuse one traced implementation for all grids, without changing the equations.
    with backend, elastic_rod():
        for elements in (4, 16, 64):
            rod = fixed_end_rod(elements)
            spacing = 1.0 / elements
            x = np.linspace(0.0, 1.0, elements + 1)
            exact = x * (1.0 - x) / 2.0
            displacement = rod.displacement
            extension = rod.extension
            force = rod.force
            load = rod.load
            assert displacement.unit.dimension == meter.dimension
            assert extension.unit.dimension == meter.dimension
            assert force.unit.dimension == (joule / meter).dimension
            assert load.unit.dimension == (joule / meter).dimension
            assert displacement.coordinate_axes == load.coordinate_axes == (coordinate_axis(NODE, range(elements + 1)),)
            assert extension.coordinate_axes == force.coordinate_axes == (coordinate_axis(ELEMENT, range(elements)),)
            np.testing.assert_allclose(displacement.values, exact, rtol=2e-4, atol=1e-6)
            np.testing.assert_allclose(extension.values, np.diff(exact), rtol=2e-4, atol=1e-6)
            np.testing.assert_allclose(force.values, 0.5 - (x[:-1] + x[1:]) / 2.0, rtol=2e-4, atol=1e-6)
            np.testing.assert_allclose(load.values[1:-1], spacing, rtol=2e-4, atol=1e-6)
            # Net endpoint nodal forces include the half-element distributed load.
            # Subtract that contribution to recover the physical support reactions.
            reactions = load.values[[0, -1]] - spacing / 2.0
            np.testing.assert_allclose(reactions, [-0.5, -0.5], rtol=2e-4, atol=1e-6)
            assert float(np.sum(load.values)) == pytest.approx(0.0, abs=1e-5)
            assert float(np.sum(reactions)) + 1.0 == pytest.approx(0.0, abs=1e-5)
