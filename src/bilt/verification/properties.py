"""Experimental mathematical property declarations.

These inert declarations do not enable verification or change model solving.
Verification operations require explicit mathematical_verification opt-in.
"""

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
from bilt.core._physical_theory import ApplicabilityCondition, CoordinateSign, PhysicalTheory
from bilt.core._quantity_kind import QuantityKind

__all__ = [
    "ApplicabilityCondition",
    "BoundaryValue",
    "Bounds",
    "Conservation",
    "Convexity",
    "CoordinateSign",
    "DifferentialIdentity",
    "Even",
    "Monotonicity",
    "NonNegative",
    "Odd",
    "PhysicalTheory",
    "QuantityKind",
    "Symmetry",
]
