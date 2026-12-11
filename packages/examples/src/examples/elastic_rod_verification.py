"""Mathematical verification alongside the spatial elastic rod preview."""

import typing

from examples.elastic_element import ElasticElement, Energy, Extension, Force, Stiffness, elastic_energy
from examples.elastic_rod import constitutive

from bilt import Implementation, Interface, equation, field, system
from bilt.verification import verify_properties
from bilt.verification.properties import (
    BoundaryValue,
    Conservation,
    Convexity,
    DifferentialIdentity,
    Monotonicity,
    NonNegative,
)

if typing.TYPE_CHECKING:
    from bilt.verification import PropertyReport


ELEMENT_PROPERTIES = (
    DifferentialIdentity("energy", "extension", "force", ("stiffness",)),
    NonNegative("energy"),
    Convexity("energy", ("extension",), ("stiffness",)),
    BoundaryValue("energy", (("extension", 0),), 0, ("stiffness",)),
    Monotonicity("force", "extension", ("stiffness",)),
)
ELEMENT_BOUNDARY = frozenset({"stiffness", "extension"})


@equation
def reversed_force(force: Force, stiffness: Stiffness, extension: Extension) -> bool:
    """A dimensionally valid but incorrect force orientation."""
    return force == -stiffness * extension


@equation
def negative_energy(energy: Energy, stiffness: Stiffness, extension: Extension) -> bool:
    """An incorrect sign for stored elastic energy."""
    return energy == -0.5 * stiffness * extension**2


def verify_element(implementation: Implementation) -> PropertyReport:
    """Check local constitutive properties conditional on nonnegative stiffness."""
    return verify_properties(
        implementation,
        ELEMENT_PROPERTIES,
        independent=ELEMENT_BOUNDARY,
        assumptions={"stiffness": "nonnegative"},
        preview=True,
    )


def element_model() -> Implementation:
    """Reuse the actual rod force equation in a scalar verification scope."""
    return Implementation(ElasticElement, [elastic_energy, constitutive])


def reversed_force_model() -> Implementation:
    """Replace the force equation but preserve the energy relation."""
    return Implementation(ElasticElement, [elastic_energy, reversed_force])


def negative_energy_model() -> Implementation:
    """Replace the energy equation but preserve the rod force relation."""
    return Implementation(ElasticElement, [negative_energy, constitutive])


@system
class ElementEndForces(metaclass=Interface):
    """Scalar illustration of the two signed contributions of one element."""

    force: Force = field()
    left_load: Force = field()
    right_load: Force = field()


@equation
def left_contribution(force: Force, left_load: Force) -> bool:
    """Give the left node the negative element force."""
    return left_load == -force


@equation
def right_contribution(force: Force, right_load: Force) -> bool:
    """Give the right node the positive element force."""
    return right_load == force


@equation
def wrong_right_contribution(force: Force, right_load: Force) -> bool:
    """Incorrectly apply the left-node sign to both endpoints."""
    return right_load == -force


def verify_end_forces(implementation: Implementation) -> PropertyReport:
    """Check cancellation of the two scalar endpoint contributions."""
    return verify_properties(
        implementation,
        (Conservation((("left_load", 1), ("right_load", 1))),),
        independent=frozenset({"force"}),
        preview=True,
    )


def end_force_model(*, wrong_sign: bool = False) -> Implementation:
    """Construct the separate scalar force-balance illustration."""
    right = wrong_right_contribution if wrong_sign else right_contribution
    return Implementation(ElementEndForces, [left_contribution, right])
