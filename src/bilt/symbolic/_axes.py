__all__ = [
    "Axis",
    "Coordinate",
    "CoordinateAxis",
    "CoordinateOffset",
    "axis",
    "coordinate_axis",
    "coordinate_offset",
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


@dataclasses.dataclass(frozen=True, slots=True)
class CoordinateOffset:
    """A positional reference from each coordinate of an axis to index i + offset."""

    axis: Axis
    offset: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.offset, int) or isinstance(self.offset, bool):
            message = "A coordinate offset must be an integer."
            raise TypeError(message)


def coordinate_offset(axis: Axis, *, offset: int = 0) -> CoordinateOffset:
    """Declare compact relative references without specifying the axis extent."""
    return CoordinateOffset(axis, offset)


@dataclasses.dataclass(frozen=True, slots=True)
class CoordinateSelection:
    """Internal immutable snapshot of a literal or relative coordinate reference.

    The source axis is supplied to sel(). Repeated references are permitted.
    The result axis must be bound with exactly one coordinate per reference.
    """

    axis: Axis
    references: tuple[Coordinate, ...]
    labels: CoordinateAxis | None = None
    offset: int | None = None


type CoordinateSelector = Coordinate | CoordinateSelection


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
