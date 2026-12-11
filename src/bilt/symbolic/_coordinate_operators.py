"""Shared symbolic metadata for a gather and its transpose (grouped sum)."""

import dataclasses
import typing

from bilt.symbolic._axes import CoordinateSelection

if typing.TYPE_CHECKING:
    from bilt.symbolic._axes import Axis


@dataclasses.dataclass(frozen=True, slots=True)
class CoordinateOperator:
    """A reference tensor interpreted as a linear map between two named axes.

    Gather replaces referenced_axis with reference.axis. Its transpose does the
    reverse, accumulating repeated references and retaining empty groups.
    Neither action needs a dense incidence matrix.
    """

    referenced_axis: Axis
    reference: CoordinateSelection
    _hash: int = dataclasses.field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_hash", hash((self.referenced_axis, self.reference)))

    def __hash__(self) -> int:
        return self._hash

    @classmethod
    def from_grouping(cls, source: Axis, mapping: CoordinateSelection) -> CoordinateOperator:
        """Recover the same gather description from a GROUP_SUM expression."""
        return cls(mapping.axis, CoordinateSelection(source, mapping.references, mapping.labels))


@dataclasses.dataclass(frozen=True, slots=True)
class ResolvedCoordinateOperator:
    """Compact forward indices and reverse adjacency for one evaluation."""

    positions: tuple[int, ...]
    groups: tuple[tuple[int, ...], ...]

    @classmethod
    def from_positions(cls, positions: tuple[int, ...], size: int) -> ResolvedCoordinateOperator:
        groups: list[list[int]] = [[] for _ in range(size)]
        for index, position in enumerate(positions):
            groups[position].append(index)
        return cls(positions, tuple(tuple(group) for group in groups))
