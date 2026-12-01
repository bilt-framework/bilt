"""Discussion probes for the 0.5 type API, not a proposed implementation.

Run this file with uv run python tests/typing/test_type_api_discussion.py.
Inspect the types in an editor or check the file with ty and Pyrefly.
The rejected expressions are described in comments so this can live alongside
the existing typing checks without intentionally breaking CI.
"""

import typing

from bilt import (
    Implementation,
    Interface,
    Number,
    Quantity,
    QuantityTensor,
    Tensor,
    dim,
    equation,
    field,
    system,
    tensor,
)
from bilt.units import kilogram, second, year
from bilt.units.dimensions import MASS

time = dim("time")

# 1. Is preserving the shape of a scalar constructor worth exposing its
# private concrete return type? Compare known construction with a general port.


def as_quantity(value: Quantity) -> Quantity:
    return value


def calendar_year(seconds_per_year: float, elapsed_seconds: float) -> int:
    return int(2020 + elapsed_seconds / seconds_per_year)


def scalar_inference(elapsed_seconds: float) -> int:
    known_scalar = 1.0 * year
    general_quantity = as_quantity(known_scalar)
    typing.assert_type(known_scalar.convert_to(second).value, float)
    typing.assert_type(general_quantity.convert_to(second).value, Number)

    # Sam's original constructor returned Quantity, like general_quantity.
    # Passing general_quantity.convert_to(second).value to calendar_year is
    # rejected: the magnitude could be a tensor. Should callers narrow explicitly,
    # or should the constructor retain knowledge of the scalar shape?
    return calendar_year(known_scalar.convert_to(second).value, elapsed_seconds)


# 2. Is Tensor a capability (has named axes) or a value category (no units)?


def unitless_shape(value: Tensor) -> tuple[int, ...]:
    return value.shape


def any_tensor_shape(value: Tensor | QuantityTensor) -> tuple[int, ...]:
    return value.shape


class HasShape(typing.Protocol):
    """Minimal example of a capability independent of physical units."""

    @property
    def shape(self) -> tuple[int, ...]: ...


def capability_shape(value: HasShape) -> tuple[int, ...]:
    return value.shape


# 3. If Tensor were broadened to accept either kind of tensor, what would
# happen to Number = float | Tensor? These aliases approximate that change
# for ordinary Python calls; they are not proposed Bilt port annotations.
type BroadTensor = Tensor | QuantityTensor
type BroadNumber = float | BroadTensor


def unitless_input(value: Number) -> Number:
    return value


def broad_input(value: BroadNumber) -> BroadNumber:
    return value


@system
class PassengerCount(metaclass=Interface):
    count: Number = field()


type Mass = typing.Annotated[Quantity, MASS]


@system
class DoubleMass(metaclass=Interface):
    mass: Mass = field()
    doubled: Mass = field()


@equation
def doubling(mass: Mass, doubled: Mass) -> bool:
    return doubled == mass * 2.0


def runtime_probes() -> None:
    """Exercise the accepted calls and runtime classification on main."""
    scalar = 2.0 * kilogram
    plain = tensor([1.0, 2.0], over=time)
    labelled = tensor([1.0, 2.0], over=time, unit=kilogram)

    assert isinstance(scalar, Quantity)
    assert isinstance(plain, Tensor)
    assert isinstance(labelled, QuantityTensor)
    assert isinstance(labelled, Quantity)
    assert not isinstance(labelled, Tensor)
    assert not isinstance(labelled, Number)

    assert unitless_shape(plain) == (2,)
    # unitless_shape(labelled) is rejected even though it only reads shape.
    assert any_tensor_shape(labelled) == (2,)
    assert capability_shape(plain) == capability_shape(labelled)

    assert unitless_input(plain) is plain
    assert broad_input(labelled) is labelled
    # unitless_input(labelled) and PassengerCount(count=labelled) are rejected
    # by type checkers today. Should a capability-based Tensor also accept
    # kilograms here, or should Number use a distinct unitless tensor type?
    typing.assert_type(PassengerCount(count=plain).count, Number)
    typing.assert_type(labelled.value, Tensor)
    # Should a quantity's magnitude guarantee it has no unit?

    # 4. The same Quantity annotation works for pointwise scalar and tensor
    # inputs. Named operations, however, require a tensor-specific annotation.
    with Implementation(DoubleMass, [doubling]):
        scalar_result = DoubleMass(mass=scalar).doubled
        tensor_result = DoubleMass(mass=labelled).doubled
    expected_scalar = 4.0
    assert float(scalar_result.value) == expected_scalar
    assert isinstance(tensor_result, QuantityTensor)
    assert tensor_result.values.tolist() == [2.0, 4.0]

    # 5. The current protocols describe symbolic arithmetic as well as
    # concrete values. This expression type-checks but raises outside a model.
    # Should a public type promise an operation its concrete values cannot do?
    try:
        typing.assert_type(plain * 2.0, Tensor)
    except NotImplementedError:
        pass
    else:
        msg = "Eager tensor arithmetic is now supported; revisit this probe."
        raise AssertionError(msg)


if __name__ == "__main__":
    runtime_probes()
    expected_year = 2021
    assert scalar_inference((1.0 * year).convert_to(second).value) == expected_year
