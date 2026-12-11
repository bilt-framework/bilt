import typing

import pytest
from examples.elastic_element import ElasticElement, elastic_element

from bilt import JAX_BACKEND, PYTHON_BACKEND
from bilt.units.units import joule, meter

if typing.TYPE_CHECKING:
    from bilt._backend._base_backend import Backend


@pytest.mark.parametrize("backend", (PYTHON_BACKEND, JAX_BACKEND), ids=("python", "jax"))
@pytest.mark.parametrize("extension", (-0.5, 0.0, 0.5))
def test_energy_derived_force_is_acausal(backend: Backend, extension: float) -> None:
    stiffness = 8.0 * joule / meter**2
    displacement = extension * meter
    expected_force = (8.0 * extension) * joule / meter
    with backend, elastic_element():
        element = ElasticElement(stiffness=stiffness, extension=displacement)
        assert element.energy == (4.0 * extension**2) * joule
        assert element.force == expected_force
        inverse = ElasticElement(stiffness=stiffness, force=expected_force)
        assert inverse.extension == displacement
