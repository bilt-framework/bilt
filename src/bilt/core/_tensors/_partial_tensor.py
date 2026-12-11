"""Immutable prescribed coordinates, distinct from complete numerical tensors."""

import dataclasses
import datetime as dt
import math
import typing

from bilt._preview import require_preview
from bilt.core._tensors._errors import BiltTensorDomainError
from bilt.symbolic._domains import Domain
from bilt.units._units import Unit

if typing.TYPE_CHECKING:
    from bilt.symbolic._axes import Axis, Coordinate, CoordinateAxis


@dataclasses.dataclass(frozen=True, slots=True)
class PartialTensor:
    """A one-axis set of prescribed scalar magnitudes; absent labels are unknown."""

    axis: Axis
    prescribed: tuple[tuple[Coordinate, int | float], ...]
    unit: Unit | None = None

    def __post_init__(self) -> None:
        require_preview("coordinate_connectivity")
        entries = tuple((label, value) for label, value in self.prescribed)
        for label, value in entries:
            if not isinstance(label, (str, int, float, dt.date)) or (
                isinstance(label, float) and not math.isfinite(label)
            ):
                message = "Partial tensor keys must be supported finite coordinate labels."
                raise BiltTensorDomainError(message)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or (isinstance(value, float) and not math.isfinite(value))
            ):
                message = "Partial tensor values must be finite real scalars."
                raise BiltTensorDomainError(message)
        if len({label for label, _ in entries}) != len(entries):
            message = "Partial tensor has duplicate prescribed labels."
            raise BiltTensorDomainError(message)
        if self.unit is not None and not isinstance(self.unit, Unit):
            message = "Partial tensor unit must be a Unit."
            raise BiltTensorDomainError(message)
        object.__setattr__(self, "prescribed", entries)

    @property
    def domain(self) -> Domain:
        """The symbolic axis, without claiming a complete concrete extent."""
        return Domain((self.axis,))

    def resolve(self, coordinates: CoordinateAxis) -> tuple[tuple[int, int | float], ...]:
        """Resolve supplied labels to zero-based positions in the full axis order."""
        if coordinates.axis != self.axis:
            message = "Partial tensor requires a matching coordinate axis."
            raise BiltTensorDomainError(message)
        positions = {label: index for index, label in enumerate(coordinates.coordinates)}
        if len(positions) != len(coordinates):
            message = "Partial tensor cannot resolve an axis with duplicate coordinate labels."
            raise BiltTensorDomainError(message)
        prescribed = dict(self.prescribed)
        if not prescribed.keys() <= positions.keys():
            message = "Partial tensor contains labels outside the bound coordinate axis."
            raise BiltTensorDomainError(message)
        return tuple((index, prescribed[label]) for label, index in positions.items() if label in prescribed)
