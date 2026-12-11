"""Validate supplied values against a system or implementation's port declarations."""

import typing

from bilt.core._system._errors import BiltInputDimensionalityError
from bilt.core._system._sentinel import MISSING
from bilt.core._tensors._errors import BiltTensorDomainError
from bilt.core._tensors._partial_tensor import PartialTensor
from bilt.core._tensors._tensors import _TensorBase
from bilt.units._category import UnitCategory
from bilt.units._quantities import _Quantity

if typing.TYPE_CHECKING:
    import collections.abc

    from bilt.core._port_declaration import PortDeclaration


def validate_inputs(
    system_name: str,
    declarations: collections.abc.Mapping[str, PortDeclaration],
    values: collections.abc.Mapping[str, object],
    *,
    allow_partial: bool = False,
) -> None:
    """Ensure every supplied value satisfies the declaration of its port."""
    for port, value in values.items():
        if value is MISSING:
            continue

        if isinstance(value, PartialTensor) and not allow_partial:
            message = f"Partial tensor input {port!r} is not yet supported by system evaluation."
            raise BiltTensorDomainError(message)

        unit = value.unit if isinstance(value, _Quantity | _TensorBase | PartialTensor) else None
        expected = declarations.get(port)
        if expected is None:
            if unit is not None:
                raise BiltInputDimensionalityError(system_name, port, expected, value)
        elif (
            unit is None
            or unit.dimension != expected.dimensionality
            or not (unit.category is UnitCategory.ABSOLUTE if expected.absolute else unit.is_relative)
            or (expected.over_a_domain and not isinstance(value, _TensorBase | PartialTensor))
            or (
                expected.required_domain is not None
                and isinstance(value, _TensorBase | PartialTensor)
                and not set(expected.required_domain.axes).issubset(value.domain.axes)
            )
        ):
            raise BiltInputDimensionalityError(system_name, port, expected, value)
