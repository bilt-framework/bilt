"""Model-level verification retains mathematical evidence and equation provenance."""

from typing import TYPE_CHECKING, Annotated

import pytest

from bilt import Implementation, Interface, Quantity, equation, field, system
from bilt.core._mathematical_properties import BoundaryValue, Convexity, DifferentialIdentity, NonNegative
from bilt.core._property_verification import verify_bound_property
from bilt.units.dimensions import ENERGY, LENGTH, MASS, TIME

if TYPE_CHECKING:
    from bilt.symbolic._algebra._sign import SignAssumption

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
def energy(e: Energy, m: Mass, v: Velocity) -> bool:
    return e == m * v**2


@equation
def momentum(p: Momentum, m: Mass, v: Velocity) -> bool:
    return p == m * v


def test_independent_checks_of_wrong_energy() -> None:
    model = Implementation(Particle, [energy, momentum])
    boundary = frozenset({"m", "v"})
    assumptions: dict[str, SignAssumption] = {"m": "nonnegative"}
    result = verify_bound_property(
        model, DifferentialIdentity("e", "v", "p", ("m",)), independent=boundary, assumptions=assumptions
    )
    assert result.status == "different"
    assert result.source_equations == frozenset({"energy", "momentum"})
    result = verify_bound_property(model, NonNegative("e"), independent=boundary, assumptions=assumptions)
    assert result.status == "proven"
    assert result.source_equations == frozenset({"energy"})
    assert result.assumptions == (("m", "nonnegative"),)
    result = verify_bound_property(
        model, Convexity("e", ("v",), ("m",)), independent=boundary, assumptions=assumptions
    )
    assert result.status == "proven"


def test_missing_assumption_remains_unknown() -> None:
    result = verify_bound_property(
        Implementation(Particle, [energy, momentum]),
        NonNegative("e"),
        independent=frozenset({"m", "v"}),
        assumptions={},
    )
    assert result.status == "unknown"


def test_reject_circular_assumptions() -> None:
    with pytest.raises(ValueError, match="independent"):
        verify_bound_property(
            Implementation(Particle, [energy, momentum]),
            NonNegative("e"),
            independent=frozenset({"m", "v"}),
            assumptions={"e": "nonnegative"},
        )


def test_not_yet_dispatched_is_explicitly_unknown() -> None:
    result = verify_bound_property(
        Implementation(Particle, [energy, momentum]),
        BoundaryValue("e", (("v", 0),), 0, ("m",)),
        independent=frozenset({"m", "v"}),
        assumptions={},
    )
    assert result.status == "unknown"
    assert result.reason
