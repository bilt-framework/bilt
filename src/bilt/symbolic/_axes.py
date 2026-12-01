__all__ = [
    "Axis",
    "Coordinate",
    "CoordinateAxis",
    "axis",
    "coordinate_axis",
]

import dataclasses
import datetime as dt
import typing

if typing.TYPE_CHECKING:
    import collections.abc

type Coordinate = str | int | float | dt.date | dt.datetime


@dataclasses.dataclass(frozen=True, slots=True)
class Axis:
    """A named symbolic tensor axis."""

    name: str

    def __str__(self) -> str:
        return self.name


@dataclasses.dataclass(frozen=True, slots=True)
class CoordinateAxis:
    """Ordered coordinates associated with a symbolic axis."""

    axis: Axis
    coordinates: tuple[Coordinate, ...]

    def __len__(self) -> int:
        return len(self.coordinates)


def axis(name: str) -> Axis:
    """Create a named symbolic axis."""
    return Axis(name)


def coordinate_axis(
    axis: Axis,
    coordinates: collections.abc.Iterable[Coordinate],
) -> CoordinateAxis:
    """Associate ordered coordinate values with an axis."""
    return CoordinateAxis(
        axis=axis,
        coordinates=tuple(coordinates),
    )
