"""Match physical quantity kinds, not names or shared dimensions."""

from fractions import Fraction
from typing import Annotated

import pytest

from bilt import Interface, Quantity, field, system
from bilt.core._mathematical_properties import (
    BoundaryValue,
    Bounds,
    Conservation,
    Convexity,
    DifferentialIdentity,
    Even,
    Monotonicity,
    NonNegative,
    Odd,
    Symmetry,
)
from bilt.core._property_matching import map_property, match_property
from bilt.core._quantity_kind import QuantityKind
from bilt.units.dimensions import ENERGY, LENGTH, MASS, TIME

KINETIC = QuantityKind("mechanics.kinetic_energy", ENERGY)
MOMENTUM = QuantityKind("mechanics.momentum", MASS * LENGTH / TIME)
VELOCITY = QuantityKind("mechanics.velocity", LENGTH / TIME)
MASS_KIND = QuantityKind("mechanics.mass", MASS)
Kinetic = Annotated[Quantity, ENERGY, KINETIC]
Momentum = Annotated[Quantity, MASS * LENGTH / TIME, MOMENTUM]
Velocity = Annotated[Quantity, LENGTH / TIME, VELOCITY]
Mass = Annotated[Quantity, MASS, MASS_KIND]
Energy = Annotated[Quantity, ENERGY]

LAW = DifferentialIdentity(KINETIC, VELOCITY, MOMENTUM, held_constant=(MASS_KIND,))


@system
class Particle(metaclass=Interface):
    e: Kinetic = field()
    p: Momentum = field()
    speed: Velocity = field()
    other_speed: Velocity = field()
    m: Mass = field()
    kinetic_energy: Energy = field()


def test_semantics_bind_independently_of_field_names() -> None:
    match = match_property(LAW, Particle.__bilt_port_declarations__, scope=frozenset({"e", "p", "speed", "m"}))
    assert match.status == "matched"
    assert match.bound == DifferentialIdentity("e", "speed", "p", ("m",))
    assert dict(match.bindings) == {KINETIC: "e", MOMENTUM: "p", VELOCITY: "speed", MASS_KIND: "m"}


def test_duplicate_kind_is_ambiguous_without_explicit_scope() -> None:
    declarations = Particle.__bilt_port_declarations__
    match = match_property(LAW, declarations, scope=frozenset(declarations))
    assert match.status == "ambiguous"
    assert match.bound is None
    assert match.ambiguous == ((VELOCITY, ("other_speed", "speed")),)


def test_dimension_and_name_do_not_substitute_for_semantics() -> None:
    match = match_property(
        LAW, Particle.__bilt_port_declarations__, scope=frozenset({"kinetic_energy", "p", "speed", "m"})
    )
    assert match.status == "missing"
    assert match.missing == (KINETIC,)
    assert match.bound is None


def test_unknown_scope_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown quantity fields"):
        match_property(LAW, Particle.__bilt_port_declarations__, scope=frozenset({"unknown"}))


def test_mapping_preserves_property_parameters() -> None:
    assert map_property(Monotonicity("e", "v", ("m",), increasing=False), str.upper) == Monotonicity(
        "E", "V", ("M",), increasing=False
    )
    assert map_property(Convexity("e", ("v",), ("m",)), str.upper) == Convexity("E", ("V",), ("M",))
    assert map_property(NonNegative("e"), str.upper) == NonNegative("E")
    assert map_property(Bounds("e", lower=0, upper=1), str.upper) == Bounds("E", lower=0, upper=1)
    assert map_property(BoundaryValue("e", (("v", Fraction(1, 3)),), 0, ("m",)), str.upper) == BoundaryValue(
        "E", (("V", Fraction(1, 3)),), 0, ("M",)
    )
    assert map_property(Symmetry("e", ("x", "y"), ("m",)), str.upper) == Symmetry("E", ("X", "Y"), ("M",))
    assert map_property(Conservation((("in", 1), ("out", -1))), str.upper) == Conservation((("IN", 1), ("OUT", -1)))


def test_parity_matching() -> None:
    scope = frozenset({"e", "p", "speed", "m"})
    declarations = Particle.__bilt_port_declarations__
    assert match_property(Even(KINETIC, VELOCITY, (MASS_KIND,)), declarations, scope=scope).bound == Even(
        "e", "speed", ("m",)
    )
    assert match_property(Odd(MOMENTUM, VELOCITY, (MASS_KIND,)), declarations, scope=scope).bound == Odd(
        "p", "speed", ("m",)
    )
