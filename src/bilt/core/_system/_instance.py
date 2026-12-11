__all__ = []

import typing

if typing.TYPE_CHECKING:
    from bilt.symbolic._axes import CoordinateAxis

    from ._implementation import Implementation
    from ._sentinel import _Missing


class SystemInstance(typing.Protocol):
    __bilt_system_coordinate_axes__: tuple[CoordinateAxis, ...]
    __bilt_system_instance_variables__: dict[str, object]
    __bilt_system_instance_inputs__: dict[str, object]
    __bilt_system_implementation__: Implementation | _Missing
