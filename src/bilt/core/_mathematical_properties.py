"""Structured mathematical property templates, independent of model binding and proof.

Selectors may be semantic quantity kinds or concrete field identifiers. A
template is an expectation, not an assumption or a proven theorem. Numerical
bounds and boundary values are expressed in coherent units. Scope, applicability
and the binding of selectors to actual quantities belong to a separate layer.
"""

from dataclasses import dataclass
from fractions import Fraction

type ExactValue = int | Fraction


@dataclass(frozen=True, slots=True)
class DifferentialIdentity[T]:
    """The partial derivative of quantity with respect to wrt equals equals."""

    quantity: T
    wrt: T
    equals: T
    held_constant: tuple[T, ...] = ()


@dataclass(frozen=True, slots=True)
class Monotonicity[T]:
    """Nondecreasing (or nonincreasing) on an applicable domain."""

    quantity: T
    wrt: T
    held_constant: tuple[T, ...] = ()
    increasing: bool = True


@dataclass(frozen=True, slots=True)
class Convexity[T]:
    """Convex jointly in the selected coordinates on a convex domain."""

    quantity: T
    wrt: tuple[T, ...]
    held_constant: tuple[T, ...] = ()


@dataclass(frozen=True, slots=True)
class NonNegative[T]:
    """A quantity is greater than or equal to zero."""

    quantity: T


@dataclass(frozen=True, slots=True)
class Bounds[T]:
    """Inclusive lower and upper bounds; either may be absent."""

    quantity: T
    lower: ExactValue | None = None
    upper: ExactValue | None = None

    def __post_init__(self) -> None:
        if self.lower is None and self.upper is None:
            msg = "At least one bound is required."
            raise ValueError(msg)
        if self.lower is not None and self.upper is not None and self.lower > self.upper:
            msg = "Lower bound exceeds upper bound."
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class BoundaryValue[T]:
    """A quantity takes a specified value at fixed coordinate values."""

    quantity: T
    at: tuple[tuple[T, ExactValue], ...]
    equals: ExactValue
    held_constant: tuple[T, ...] = ()


@dataclass(frozen=True, slots=True)
class Symmetry[T]:
    """A quantity is invariant under exchanging two independent coordinates."""

    quantity: T
    exchange: tuple[T, T]
    held_constant: tuple[T, ...] = ()


@dataclass(frozen=True, slots=True)
class Even[T]:
    """A quantity is invariant under reversal of one independent coordinate."""

    quantity: T
    wrt: T
    held_constant: tuple[T, ...] = ()


@dataclass(frozen=True, slots=True)
class Odd[T]:
    """A quantity changes sign under reversal of one independent coordinate."""

    quantity: T
    wrt: T
    held_constant: tuple[T, ...] = ()


@dataclass(frozen=True, slots=True)
class Conservation[T]:
    """A signed sum of bound flows, sources and accumulation terms vanishes.

    This representation does not infer orientation or control volumes.
    """

    terms: tuple[tuple[T, ExactValue], ...]
