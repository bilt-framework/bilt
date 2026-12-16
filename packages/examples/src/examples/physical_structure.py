"""Dimensioned but semantically unlabelled mechanics structure discovery."""

from typing import Annotated

from bilt import Implementation, Interface, Quantity, equation, field, system
from bilt.units.dimensions import ENERGY, LENGTH, MASS, TIME

A = Annotated[Quantity, ENERGY]
B = Annotated[Quantity, MASS]
C = Annotated[Quantity, LENGTH / TIME]
D = Annotated[Quantity, MASS * LENGTH / TIME]


@system
class AnonymousParticle(metaclass=Interface):
    """No quantity-kind metadata or physically meaningful field names."""

    a: A = field()
    b: B = field()
    c: C = field()
    d: D = field()


@equation
def first(a: A, b: B, c: C) -> bool:
    """A quadratic relationship."""
    return a == 0.5 * b * c**2


@equation
def second(b: B, c: C, d: D) -> bool:
    """A linear relationship."""
    return d == b * c


@equation
def wrong_first(a: A, b: B, c: C) -> bool:
    """Dimensionally valid but inconsistent with the conjugate relationship."""
    return a == b * c**2


def anonymous_particle(*, incorrect: bool = False, include_conjugate: bool = True) -> Implementation:
    """Construct a dimension-only model, optionally withholding a relationship."""
    components = [wrong_first if incorrect else first]
    if include_conjugate:
        components.append(second)
    return Implementation(AnonymousParticle, components)
