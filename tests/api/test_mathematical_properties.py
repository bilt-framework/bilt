"""Mathematical expectations are immutable and separate from binding."""

from dataclasses import FrozenInstanceError
from fractions import Fraction

import pytest

from bilt.core._mathematical_properties import (
    BoundaryValue,
    Bounds,
    Conservation,
    Convexity,
    DifferentialIdentity,
    Monotonicity,
    NonNegative,
    Symmetry,
)


def test_differential_identity_retains_independent_roles() -> None:
    identity = DifferentialIdentity("kinetic_energy", "velocity", "momentum", held_constant=("mass",))
    assert identity.held_constant == ("mass",)
    assert identity == DifferentialIdentity("kinetic_energy", "velocity", "momentum", ("mass",))
    with pytest.raises(FrozenInstanceError):
        setattr(identity, "quantity", "thermal_energy")  # noqa: B010


def test_order_and_domain_sensitive_properties_are_distinct() -> None:
    increasing = Monotonicity("energy", "speed", ("mass",))
    decreasing = Monotonicity("energy", "speed", ("mass",), increasing=False)
    assert increasing != decreasing
    assert Convexity("energy", ("speed", "mass")).wrt == ("speed", "mass")
    assert Symmetry("response", ("x", "y")).exchange == ("x", "y")


def test_bounds_and_boundary_values_preserve_exact_coefficients() -> None:
    bounds = Bounds("efficiency", lower=0, upper=1)
    assert bounds.lower == 0
    assert bounds.upper == 1
    assert NonNegative("mass").quantity == "mass"
    assert BoundaryValue("f", (("x", Fraction(1, 3)),), 0).at == (("x", Fraction(1, 3)),)
    with pytest.raises(ValueError, match="At least one"):
        Bounds("efficiency")
    with pytest.raises(ValueError, match="exceeds"):
        Bounds("efficiency", lower=2, upper=1)


def test_conservation_retains_explicit_orientation() -> None:
    balance = Conservation((("inlet", 1), ("outlet", -1), ("accumulation", -1)))
    assert balance.terms == (("inlet", 1), ("outlet", -1), ("accumulation", -1))
