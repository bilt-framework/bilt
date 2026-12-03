"""Structural identity for axes introduced by computational blocks."""

import dataclasses
import hashlib

from bilt.symbolic._axes import Axis


@dataclasses.dataclass(frozen=True, slots=True)
class AxisProvenance:
    """Identify a formulation independently of the selected matching and plan order."""

    path: tuple[str, ...]
    constituents: tuple[str, ...]
    unknowns: tuple[str, ...]
    inputs: tuple[str, ...]


@dataclasses.dataclass(frozen=True, slots=True)
class GeneratedAxis(Axis):
    """An internal axis whose identity is distinct from a user-defined name."""

    provenance: AxisProvenance


def generated_axis(provenance: AxisProvenance) -> GeneratedAxis:
    """Construct a reproducible symbolic axis without a runtime extent."""
    digest = hashlib.sha256(repr(provenance).encode("utf-8")).hexdigest()
    return GeneratedAxis(f"__bilt_generated_{digest}", provenance)
