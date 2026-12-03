import dataclasses
import functools
from typing import TYPE_CHECKING, SupportsFloat, cast

import numpy as np

from bilt.core._canonical_ordering import canonicalized
from bilt.core._evaluation_context import current_evaluation
from bilt.core._tensors._tensors import _TensorBase, tensor
from bilt.units._quantities import _Quantity
from bilt.units._units import BASE_UNIT_SYSTEM

if TYPE_CHECKING:
    from bilt.core._canonical_ordering import CanonicalizedDomain
    from bilt.core._port_declaration import PortDeclaration
    from bilt.symbolic._domains import Domain
    from bilt.units import Unit


@dataclasses.dataclass(frozen=True)
class LiftingPlan:
    output_domain: CanonicalizedDomain
    squeezed_axes: tuple[int, ...]
    output_unit: Unit | None
    tensor_required: bool = False

    @functools.cached_property
    def should_lift_into_tensor(self) -> bool:
        return self.tensor_required or not self.output_domain.domain.is_scalar


def lower_inputs(inputs: dict[str, object]) -> dict[str, object]:
    lowered_inputs: dict[str, object] = {}
    for input_name, input_value in inputs.items():
        if isinstance(input_value, _TensorBase):
            values = _aligned_values(input_value)
            if input_value.unit is None:
                lowered_inputs[input_name] = values
            else:
                lowered_inputs[input_name] = BASE_UNIT_SYSTEM.coherent_value(
                    _Quantity(cast("float", values), input_value.unit)
                )
        elif isinstance(input_value, _Quantity):
            lowered_inputs[input_name] = BASE_UNIT_SYSTEM.coherent_value(input_value)
        else:
            lowered_inputs[input_name] = input_value
    return lowered_inputs


def _aligned_values(value: _TensorBase) -> np.ndarray:
    values = value.values
    if not value.coordinate_axes:
        return values
    registry = current_evaluation().domains
    for axis in value.coordinate_axes:
        positions = registry.alignment_positions(axis)
        if positions != tuple(range(len(axis))):
            values = np.take(values, positions, axis=value.domain.axes.index(axis.axis))
    return values


def generate_lifting_plan(
    output_domain: Domain,
    output_declaration: PortDeclaration | None = None,
) -> LiftingPlan:
    canonical_order = current_evaluation().canonical_order
    return LiftingPlan(
        output_domain=canonicalized(output_domain, canonical_order),
        squeezed_axes=tuple(
            axis for axis, named_axis in enumerate(canonical_order.axes) if named_axis not in output_domain.axes
        ),
        output_unit=None if output_declaration is None else output_declaration.coherent_unit,
        tensor_required=output_declaration is not None and output_declaration.over_a_domain,
    )


def lift_output(output_value: object, lifting_plan: LiftingPlan) -> _TensorBase | object:
    if lifting_plan.squeezed_axes:
        output_value = _squeeze_axes(output_value, lifting_plan.squeezed_axes)
    if lifting_plan.should_lift_into_tensor:
        output_domain = lifting_plan.output_domain.domain
        result = cast("_TensorBase", tensor(output_value, over=output_domain.axes, unit=lifting_plan.output_unit))
        output_value = dataclasses.replace(
            result, coordinate_axes=current_evaluation().domains.coordinate_axes(output_domain)
        )
    elif lifting_plan.output_unit is not None:
        output_value = _Quantity(float(cast("SupportsFloat", output_value)), lifting_plan.output_unit)
    return output_value


def _squeeze_axes(value: object, axes: tuple[int, ...]) -> object:
    # Scalar intermediates have no axes to remove, even in a batched JAX call.
    if getattr(value, "ndim", None) == 0:
        return value
    squeeze = getattr(value, "squeeze", None)
    if squeeze is None:
        return value
    return squeeze(axis=axes)
