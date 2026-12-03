"""Named construction and alignment use the existing tensor interface."""

import typing

import numpy as np
import pytest

from bilt import (
    JAX_BACKEND,
    PYTHON_BACKEND,
    Implementation,
    Interface,
    Tensor,
    axis,
    coordinate_axis,
    equation,
    field,
    system,
    tensor,
)
from bilt.errors import BiltTensorDomainError
from bilt.units import meter

if typing.TYPE_CHECKING:
    from bilt._backend import Backend

NODE = axis("node")


@system
class Addition(metaclass=Interface):
    a: Tensor = field()
    b: Tensor = field()
    result: Tensor = field()


@equation
def addition(a: Tensor, b: Tensor, result: Tensor) -> bool:
    return result == a + b


def test_mapping_preserves_labels_and_units() -> None:
    value = tensor({"left": 2.0, "right": 3.0}, over=NODE) * meter
    assert value.coordinate_axes == (coordinate_axis(NODE, ("left", "right")),)
    assert value.value.coordinate_axes == value.coordinate_axes
    assert value.unit == meter


@pytest.mark.parametrize("backend", (PYTHON_BACKEND, JAX_BACKEND), ids=("python", "jax"))
def test_named_inputs_align_by_label(backend: Backend) -> None:
    with backend, Implementation(Addition, [addition]):
        result = Addition(
            a=tensor({"left": 2.0, "right": 3.0}, over=NODE),
            b=tensor({"right": 10.0, "left": 20.0}, over=NODE),
        ).result
    assert result.coordinate_axes == (coordinate_axis(NODE, ("left", "right")),)
    np.testing.assert_allclose(result.values, [22.0, 13.0])


def test_mapping_requires_one_axis() -> None:
    with pytest.raises(BiltTensorDomainError, match="exactly one axis"):
        tensor({"left": 2.0}, over=(NODE, axis("case")))
