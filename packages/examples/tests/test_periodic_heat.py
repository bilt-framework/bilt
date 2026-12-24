"""Validate the periodic heat stencil against independent array operations."""

import typing

import numpy as np
import pytest
from examples.periodic_heat import HeatPlate, X, Y, plate

from bilt import JAX_BACKEND, PYTHON_BACKEND, tensor
from bilt.errors import BiltAnalysisError
from bilt.units import kelvin, meter, second

if typing.TYPE_CHECKING:
    from bilt._backend import Backend


@pytest.mark.parametrize("backend", (PYTHON_BACKEND, JAX_BACKEND), ids=("python", "jax"))
def test_rectangular_periodic_plate(backend: Backend) -> None:
    with backend, plate:
        for values in (np.ones((2, 3)), np.eye(5, 7), np.arange(12.0).reshape(4, 3)):
            expected = np.zeros_like(values)
            for i, h in enumerate((1.0, 2.0)):
                expected += (np.roll(values, 1, axis=i) - 2 * values + np.roll(values, -1, axis=i)) / h**2
            for data, axes, reference in ((values, (Y, X), expected), (values.T, (X, Y), expected.T)):
                model = HeatPlate(
                    temperature=tensor(data, over=axes, unit=kelvin),
                    dx=2 * meter,
                    dy=1 * meter,
                    diffusivity=1 * meter**2 / second,
                )
                rate = model.rate
                assert rate.domain.axes == axes
                assert rate.unit == kelvin / second
                np.testing.assert_allclose(rate.values, reference)
                assert rate.values.sum() == 0


def test_laplacian_cannot_be_inverted_pointwise() -> None:
    with plate:
        model = HeatPlate(
            rate=tensor(np.zeros((3, 4)), over=(X, Y), unit=kelvin / second),
            dx=2 * meter,
            dy=1 * meter,
            diffusivity=1 * meter**2 / second,
        )
        with pytest.raises(BiltAnalysisError, match="Cannot compute temperature"):
            _ = model.temperature
