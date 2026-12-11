"""Semantic names for physical quantities, orthogonal to dimensional algebra."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bilt.units import Dimension


@dataclass(frozen=True, slots=True)
class QuantityKind:
    """A named physical meaning with a required dimension.

    Names should be namespaced by their defining library. This metadata does
    not encode an entity, reference frame, physical regime or a proven law.
    It does not participate in unit conversion or dimensional compatibility.
    """

    name: str
    dimension: Dimension

    def __post_init__(self) -> None:
        if not self.name.strip():
            msg = "Quantity kind name must be nonempty."
            raise ValueError(msg)
