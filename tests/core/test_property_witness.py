"""Candidate searches preserve property semantics and validation obligations."""

from fractions import Fraction
from typing import Annotated

from bilt import Implementation, Interface, Quantity, equation, field, system
from bilt.core._mathematical_properties import BoundaryValue, Convexity, DifferentialIdentity, NonNegative
from bilt.core._property_verification import verify_bound_property
from bilt.core._property_witness import search_property_witnesses
from bilt.units import joule
from bilt.units.dimensions import ENERGY, LENGTH, MASS, TIME

Mass = Annotated[Quantity, MASS]
Velocity = Annotated[Quantity, LENGTH / TIME]
Energy = Annotated[Quantity, ENERGY]
Momentum = Annotated[Quantity, MASS * LENGTH / TIME]


@system
class Particle(metaclass=Interface):
    m: Mass = field()
    v: Velocity = field()
    e: Energy = field()
    p: Momentum = field()


@equation
def wrong_energy(e: Energy, m: Mass, v: Velocity) -> bool:
    return e == -0.5 * m * v**2 + 1.0 * joule


@equation
def momentum(p: Momentum, m: Mass, v: Velocity) -> bool:
    return p == m * v


BOUNDARY = frozenset({"m", "v"})


def test_nonnegative_energy_witness_is_not_disproof() -> None:
    verification = verify_bound_property(
        Implementation(Particle, [wrong_energy, momentum]),
        NonNegative("e"),
        independent=BOUNDARY,
        assumptions={"m": "nonnegative"},
    )
    result = search_property_witnesses(verification, candidates={"m": (2,), "v": (3,)})
    obligation, search = result.searches[0]
    assert obligation.kind == "point"
    assert search.witness is not None
    assert search.witness.residual == Fraction(-8)
    assert result.verification.status == "unknown"


def test_derivative_witness_requires_local_validation() -> None:
    verification = verify_bound_property(
        Implementation(Particle, [wrong_energy, momentum]),
        Convexity("e", ("v",), ("m",)),
        independent=BOUNDARY,
        assumptions={"m": "nonnegative"},
    )
    obligation, search = search_property_witnesses(verification, candidates={"m": (2,), "v": (3,)}).searches[0]
    assert obligation.kind == "derivative"
    assert search.witness is not None
    assert search.witness.residual == Fraction(-2)


def test_boundary_value_forces_fixed_coordinate() -> None:
    verification = verify_bound_property(
        Implementation(Particle, [wrong_energy, momentum]),
        BoundaryValue("e", (("v", 0),), 0, ("m",)),
        independent=BOUNDARY,
        assumptions={"m": "nonnegative"},
    )
    _, search = search_property_witnesses(verification, candidates={"m": (2,)}).searches[0]
    assert search.witness is not None
    assert dict(search.witness.coordinates)["v"] == 0
    assert search.witness.residual == 1
    _, excluded = search_property_witnesses(verification, candidates={"v": (1,)}).searches[0]
    assert excluded.witness is None


def test_differential_identity_preserves_requirement() -> None:
    verification = verify_bound_property(
        Implementation(Particle, [wrong_energy, momentum]),
        DifferentialIdentity("e", "v", "p", ("m",)),
        independent=BOUNDARY,
        assumptions={"m": "nonnegative"},
    )
    obligation, search = search_property_witnesses(verification, candidates={"m": (2,), "v": (3,)}).searches[0]
    assert obligation.kind == "derivative"
    assert obligation.requirement == "zero"
    assert search.witness is not None
    assert search.witness.residual == Fraction(-12)
