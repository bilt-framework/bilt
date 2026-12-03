import dataclasses
import typing

from bilt.core._evaluation_context import current_evaluation
from bilt.core._tensors._tensors import _TensorBase

if typing.TYPE_CHECKING:
    from collections.abc import Mapping

    from bilt.symbolic._domains import Domain


@dataclasses.dataclass(frozen=True)
class AlignmentPlan:
    target_to_source_dim_mappings: dict[str, tuple[int | None, ...]]


def generate_alignment_plan(inputs: dict[str, object]) -> AlignmentPlan:
    tensor_inputs = {
        input_name: input_value.domain
        for input_name, input_value in inputs.items()
        if isinstance(input_value, _TensorBase)
    }

    return generate_domain_alignment_plan(tensor_inputs, current_evaluation().canonical_order)


def generate_domain_alignment_plan(domains: Mapping[str, Domain], canonical_order: Domain) -> AlignmentPlan:
    """Plan positional alignment from symbolic domains alone, without concrete extents."""
    target_to_source_dim_mappings: dict[str, tuple[int | None, ...]] = {}

    for tensor_name, domain in domains.items():
        mapping: list[int | None] = []

        for named_axis in canonical_order.axes:
            if named_axis in domain.axes:
                mapping.append(domain.axes.index(named_axis))
            else:
                mapping.append(None)

        target_to_source_dim_mappings[tensor_name] = tuple(mapping)

    return AlignmentPlan(target_to_source_dim_mappings)
