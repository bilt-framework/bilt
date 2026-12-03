import itertools

__all__ = [
    "as_domain",
    "domain",
]

import dataclasses
from collections.abc import Iterable

from bilt.symbolic._axes import Axis
from bilt.symbolic._errors import BiltInvalidDomainError

type DomainLike = Domain | Axis | Iterable[Axis]


@dataclasses.dataclass(frozen=True, slots=True)
class Domain:
    """An ordered collection of symbolic axes.

    A scalar has an empty domain. Sharing an axis represents an intentional
    shared coordinate space. User-defined axes compare by name; generated axes
    also carry structural identity.
    """

    axes: tuple[Axis, ...] = ()

    def __post_init__(self) -> None:
        if len(set(self.axes)) != len(self.axes):
            message = "A domain cannot contain the same axis more than once."
            raise BiltInvalidDomainError(message)

    @classmethod
    def scalar(cls) -> Domain:
        return cls()

    @property
    def is_scalar(self) -> bool:
        return not self.axes

    def __str__(self) -> str:
        if self.is_scalar:
            return "scalar"

        return "[" + ", ".join(str(axis) for axis in self.axes) + "]"


def domain(*axes: Axis) -> Domain:
    return Domain(axes)


def as_domain(value: DomainLike) -> Domain:
    if isinstance(value, Domain):
        return value

    if isinstance(value, Axis):
        return Domain((value,))

    return Domain(tuple(value))


def union(*domains: Domain) -> Domain:
    flattened_axes_in_original_order = itertools.chain.from_iterable(domain.axes for domain in domains)
    unique_axes_in_original_order = tuple(dict.fromkeys(flattened_axes_in_original_order))
    return Domain(unique_axes_in_original_order)
