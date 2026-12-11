import dataclasses
import typing

import numpy as np
import pytest

from bilt import (
    JAX_BACKEND,
    PYTHON_BACKEND,
    Implementation,
    Interface,
    Quantity,
    QuantityTensor,
    Tensor,
    coordinate_axis,
    equation,
    field,
    preview,
    system,
    tensor,
)
from bilt.core._tensors._tensors import _QuantityTensor, _Tensor
from bilt.errors import (
    BiltDimensionalityError,
    BiltDomainBindingError,
    BiltPreviewError,
    BiltTensorDomainError,
    BiltUnitError,
)
from bilt.symbolic._axes import axis
from bilt.symbolic._domains import domain
from bilt.units import (
    Unit,
    absolute_celsius,
    absolute_kelvin,
    absolute_year,
    gram,
    kelvin,
    kilogram,
    meter,
    second,
)

if typing.TYPE_CHECKING:
    from bilt._backend import Backend


def test_scalar_tensor() -> None:
    result = tensor(2.0)
    expected = 2.0

    assert result.domain.is_scalar
    assert result.shape == ()
    assert result.ndim == 0
    assert result.values == expected


def test_tensor_over_dimension() -> None:
    time = axis("time")

    result = tensor([1.0, 2.0], over=time)

    assert result.domain == domain(time)
    np.testing.assert_array_equal(result.values, [1.0, 2.0])


def test_tensor_rejects_missing_domain() -> None:
    with pytest.raises(
        BiltTensorDomainError,
        match="Non-scalar values need an explicit domain",
    ):
        tensor([1.0, 2.0])


def test_tensor_rejects_incorrect_rank() -> None:
    time = axis("time")

    with pytest.raises(
        BiltTensorDomainError,
        match="Value rank 2 does not match domain rank 1",
    ):
        _Tensor(
            values=np.array([[1.0, 2.0]]),
            domain=domain(time),
        )


def test_tensor_rejects_over_and_domain() -> None:
    time = axis("time")

    with pytest.raises(
        BiltTensorDomainError,
        match="Pass either over= or domain=, not both",
    ):
        tensor(
            [1.0, 2.0],
            over=time,
            domain=domain(time),
        )


def test_tensor_arithmetic_is_not_implemented() -> None:
    time = axis("time")
    left = tensor([1.0, 2.0], over=time)
    right = tensor([3.0, 4.0], over=time)

    with pytest.raises(
        NotImplementedError,
        match="Operations will be dispatched through an active backend",
    ):
        left + right


def test_a_tensor_has_no_unit_by_default() -> None:
    assert not isinstance(tensor([1.0, 2.0], over=axis("time")), Quantity)


def test_a_tensor_takes_a_unit_at_construction() -> None:
    result = tensor([1.0, 2.0], over=axis("time"), unit=gram)

    assert result.unit is gram
    np.testing.assert_array_equal(result.values, [1.0, 2.0])


def test_a_scalar_tensor_keeps_its_unit() -> None:
    result = tensor(3.0, unit=gram)

    assert result.domain.is_scalar
    assert result.unit is gram


def test_multiplying_an_unlabelled_tensor_by_a_unit_labels_it() -> None:
    time = axis("time")

    result = tensor([1.0, 2.0], over=time) * gram

    assert result.unit is gram
    assert result.domain == domain(time)
    np.testing.assert_array_equal(result.values, [1.0, 2.0])


def test_a_unit_may_not_premultiply_an_unlabelled_tensor() -> None:
    with pytest.raises(TypeError):
        gram * tensor([1.0, 2.0], over=axis("time"))


def test_an_unlabelled_tensor_may_not_be_divided_by_a_unit() -> None:
    with pytest.raises(TypeError):
        tensor([1.0, 2.0], over=axis("time")) / gram


def test_multiplying_a_labelled_tensor_by_a_unit_composes_the_units() -> None:
    labelled = tensor([1.0, 2.0], over=axis("time"), unit=gram)

    result = labelled * meter

    assert result.unit == gram * meter
    np.testing.assert_array_equal(result.values, [1.0, 2.0])


def test_a_unit_premultiplying_a_labelled_tensor_composes_the_units() -> None:
    labelled = tensor([1.0, 2.0], over=axis("time"), unit=gram)

    result = meter * labelled

    assert result.unit == meter * gram
    np.testing.assert_array_equal(result.values, [1.0, 2.0])


def test_dividing_a_labelled_tensor_by_a_unit_composes_the_units() -> None:
    labelled = tensor([1.0, 2.0], over=axis("time"), unit=gram)

    result = labelled / second

    assert result.unit == gram / second
    np.testing.assert_array_equal(result.values, [1.0, 2.0])


def test_a_unit_may_not_be_divided_by_a_tensor() -> None:
    labelled = tensor([1.0, 2.0], over=axis("time"), unit=gram)

    with pytest.raises(NotImplementedError, match="Operations will be dispatched through an active backend"):
        gram / labelled


def test_labelling_a_tensor_with_an_absolute_unit_composes_as_a_scalar_does() -> None:
    labelled = tensor([1.0, 2.0], over=axis("time"), unit=gram)

    result = labelled * absolute_celsius

    assert result.unit == gram * absolute_celsius


@pytest.mark.parametrize(
    "operand",
    (
        pytest.param(2.0, id="number"),
        pytest.param(tensor([3.0, 4.0], over=axis("other")), id="tensor"),
    ),
)
def test_tensor_multiplication_outside_the_unit_system_still_raises(operand: object) -> None:
    labelled = tensor([1.0, 2.0], over=axis("time"), unit=gram)

    with pytest.raises(NotImplementedError, match="Operations will be dispatched through an active backend"):
        labelled * typing.cast("float", operand)


def test_negating_a_labelled_tensor_still_raises() -> None:
    labelled = tensor([1.0, 2.0], over=axis("time"), unit=gram)

    with pytest.raises(NotImplementedError, match="Operations will be dispatched through an active backend"):
        _ = -labelled


def test_converting_a_tensor_rescales_its_values() -> None:
    time = axis("time")
    labelled = tensor([1000.0, 2000.0], over=time, unit=gram)

    result = labelled.convert_to(kilogram)

    assert result.unit is kilogram
    assert result.domain == domain(time)
    np.testing.assert_allclose(result.values, [1.0, 2.0])


def test_converting_an_absolute_tensor_applies_the_offset() -> None:
    labelled = tensor([0.0, 100.0], over=axis("time"), unit=absolute_celsius)

    result = labelled.convert_to(absolute_kelvin)

    assert result.unit is absolute_kelvin
    np.testing.assert_allclose(result.values, [273.15, 373.15])


def test_converting_a_tensor_to_its_own_absolute_unit_leaves_it_alone() -> None:
    labelled = tensor([2020.0, 2021.0], over=axis("time"), unit=absolute_year)

    result = labelled.convert_to(absolute_year)

    assert result.unit is absolute_year
    np.testing.assert_array_equal(result.values, [2020.0, 2021.0])


def test_converting_a_tensor_to_a_wrong_dimensionality_raises() -> None:
    labelled = tensor([1.0, 2.0], over=axis("time"), unit=gram)

    with pytest.raises(BiltDimensionalityError):
        labelled.convert_to(meter)


def test_converting_a_tensor_between_absolute_and_relative_raises() -> None:
    labelled = tensor([1.0, 2.0], over=axis("time"), unit=absolute_celsius)

    with pytest.raises(BiltUnitError):
        labelled.convert_to(kelvin)


def test_converting_an_unlabelled_tensor_raises_and_names_the_label() -> None:
    unlabelled = tensor([1.0, 2.0], over=axis("time"))

    with pytest.raises(BiltUnitError, match=r"tensor\(\.\.\., unit=\.\.\.\)"):
        typing.cast("_Tensor", unlabelled).convert_to(kilogram)


def test_typed_tensor_factory_and_magnitude_contract() -> None:
    varied = tensor([1000.0, 2000.0], over=axis("time"), unit=gram)
    typing.assert_type(varied, QuantityTensor)
    typing.assert_type(varied.unit, Unit)
    typing.assert_type(varied.value, Tensor)
    assert isinstance(varied, QuantityTensor)
    assert not isinstance(varied.value, Quantity)
    assert varied.value.domain == varied.domain
    np.testing.assert_array_equal(varied.value.values, varied.values)

    plain = tensor([1.0, 2.0], over=axis("time"))
    typing.assert_type(plain, Tensor)
    assert isinstance(plain, Tensor)
    assert not isinstance(plain, QuantityTensor)


def _tensor_with_optional_unit(maybe_unit: Unit | None) -> Tensor | QuantityTensor:
    result = tensor([1.0, 2.0], over=axis("time"), unit=maybe_unit)
    typing.assert_type(result, Tensor | QuantityTensor)
    return result


def test_optional_unit_factory_has_conservative_static_return() -> None:
    assert isinstance(_tensor_with_optional_unit(gram), QuantityTensor)
    assert not isinstance(_tensor_with_optional_unit(None), QuantityTensor)


def test_quantity_tensor_preserves_concrete_type_and_rejects_missing_unit() -> None:
    labelled = tensor([1000.0, 2000.0], over=axis("time"), unit=gram)
    converted = labelled.convert_to(kilogram)
    typing.assert_type(converted, QuantityTensor)
    assert type(converted) is _QuantityTensor

    concrete = typing.cast("_QuantityTensor", labelled)
    updated = dataclasses.replace(concrete, values=np.asarray([3.0, 4.0]))
    assert type(updated) is _QuantityTensor
    assert updated.unit is gram

    with pytest.raises(BiltUnitError, match="requires a physical unit"):
        dataclasses.replace(concrete, unit=typing.cast("Unit", None))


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
    with preview("coordinate_connectivity"):
        value = tensor({"left": 2.0, "right": 3.0}, over=NODE) * meter
    assert value.coordinate_axes == (coordinate_axis(NODE, ("left", "right")),)
    assert value.value.coordinate_axes == value.coordinate_axes
    assert value.unit == meter


@pytest.mark.parametrize("backend", (PYTHON_BACKEND, JAX_BACKEND), ids=("python", "jax"))
def test_named_inputs_align_by_label(backend: Backend) -> None:
    with preview("coordinate_connectivity"):
        a = tensor({"left": 2.0, "right": 3.0}, over=NODE)
        b = tensor({"right": 10.0, "left": 20.0}, over=NODE)
    with backend, Implementation(Addition, [addition]):
        result = Addition(a=a, b=b).result
    assert result.coordinate_axes == (coordinate_axis(NODE, ("left", "right")),)
    np.testing.assert_allclose(result.values, [22.0, 13.0])


def test_mapping_requires_one_axis() -> None:
    with preview("coordinate_connectivity"), pytest.raises(BiltTensorDomainError, match="exactly one axis"):
        tensor({"left": 2.0}, over=(NODE, axis("case")))


def test_mapping_requires_preview() -> None:
    with pytest.raises(BiltPreviewError, match="coordinate_connectivity"):
        tensor({"left": 2.0}, over=NODE)
    assert tensor([2.0], over=NODE).coordinate_axes == ()


@pytest.mark.parametrize("backend", (PYTHON_BACKEND, JAX_BACKEND), ids=("python", "jax"))
def test_named_inputs_reject_incompatible_labels(backend: Backend) -> None:
    with preview("coordinate_connectivity"):
        a = tensor({"left": 2.0, "right": 3.0}, over=NODE)
        b = tensor({"left": 10.0, "middle": 20.0}, over=NODE)
    with (
        backend,
        Implementation(Addition, [addition]),
        pytest.raises(BiltDomainBindingError, match="incompatible coordinate labels"),
    ):
        _ = Addition(a=a, b=b).result
