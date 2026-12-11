"""Partial coordinate mappings are not complete numerical inputs."""

import math
import typing

import pytest

from bilt import (
    PYTHON_BACKEND,
    Implementation,
    Interface,
    PartialTensor,
    Tensor,
    axis,
    coordinate_axis,
    domain,
    equation,
    field,
    preview,
    system,
    tensor,
)
from bilt.errors import BiltDomainRegistryError, BiltPreviewError, BiltTensorDomainError
from bilt.units import meter

NODE = axis("node")


def test_partial_tensor_retains_only_prescribed_values() -> None:
    supplied = {4: 7.0, 0: 0.0}
    with preview("coordinate_connectivity"):
        partial = tensor(supplied, over=NODE, partial=True, unit=meter)
    supplied.clear()
    assert isinstance(partial, PartialTensor)
    assert partial.domain == domain(NODE)
    assert partial.unit == meter
    assert partial.prescribed == ((4, 7.0), (0, 0.0))
    assert partial.resolve(coordinate_axis(NODE, range(5))) == ((0, 0.0), (4, 7.0))
    assert partial.resolve(coordinate_axis(NODE, (4, 3, 2, 1, 0))) == ((0, 7.0), (4, 0.0))


def test_ordinary_mapping_is_still_a_complete_tensor() -> None:
    with preview("coordinate_connectivity"):
        complete = tensor({0: 1.0, 4: 2.0}, over=NODE)
    assert complete.coordinate_axes == (coordinate_axis(NODE, (0, 4)),)
    assert complete.shape == (2,)


def test_partial_tensor_requires_preview() -> None:
    with pytest.raises(BiltPreviewError, match="coordinate_connectivity"):
        tensor({0: 1.0}, over=NODE, partial=True)


@pytest.mark.parametrize("values", ([1.0], {0: [1.0]}, {0: math.nan}, {0: math.inf}, {0: "one"}, {0: True}))
def test_partial_tensor_rejects_non_scalar_or_nonfinite_values(values: object) -> None:
    with preview("coordinate_connectivity"), pytest.raises(BiltTensorDomainError):
        tensor(values, over=NODE, partial=True)


def test_partial_tensor_requires_one_axis() -> None:
    with preview("coordinate_connectivity"), pytest.raises(BiltTensorDomainError, match="exactly one axis"):
        tensor({0: 1.0}, over=(NODE, axis("case")), partial=True)


def test_partial_tensor_validates_bound_coordinates() -> None:
    with preview("coordinate_connectivity"):
        partial = tensor({4: 1.0}, over=NODE, partial=True)
    with pytest.raises(BiltTensorDomainError, match="outside"):
        partial.resolve(coordinate_axis(NODE, (0, 1)))
    with pytest.raises(BiltTensorDomainError, match="duplicate"):
        partial.resolve(coordinate_axis(NODE, (4, 4)))
    with pytest.raises(BiltTensorDomainError, match="matching"):
        partial.resolve(coordinate_axis(axis("other"), (4,)))


def test_empty_partial_tensor_is_entirely_unspecified() -> None:
    with preview("coordinate_connectivity"):
        partial = tensor({}, over=NODE, partial=True)
    assert partial.resolve(coordinate_axis(NODE, range(5))) == ()


@system
class Selection(metaclass=Interface):
    values: Tensor = field()
    result: Tensor = field()


@equation
def copy_values(values: Tensor, result: Tensor) -> bool:
    return result == values


def test_system_constructor_validates_partial_axes() -> None:
    with preview("coordinate_connectivity"):
        partial = tensor({0: 1.0}, over=NODE, partial=True)
        make_selection = typing.cast("typing.Callable[..., Selection]", Selection)
        with pytest.raises(BiltDomainRegistryError):
            make_selection(values=partial)
        with pytest.raises(BiltTensorDomainError, match="outside"):
            make_selection(values=partial, axes=(coordinate_axis(NODE, (1, 2)),))


def test_direct_implementation_evaluation_requires_partial_axes() -> None:
    with preview("coordinate_connectivity"):
        partial = tensor({0: 1.0}, over=NODE, partial=True)
    implementation = Implementation(Selection, [copy_values])
    with pytest.raises(BiltDomainRegistryError):
        implementation.evaluate({"values": partial}, "result", PYTHON_BACKEND)
