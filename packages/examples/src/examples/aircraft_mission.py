"""Sequential aircraft mission mass balance with prescribed fuel fractions (kg)."""

import typing

from bilt import Implementation, Interface, Tensor, axis, domain, equation, field, system, tensor

SEGMENT = axis("mission_segment")
EXIT = axis("segment_exit")
SEGMENTS = ("climb", "cruise", "descent")

SegmentValues = typing.Annotated[Tensor, domain(SEGMENT)]
ExitValues = typing.Annotated[Tensor, domain(EXIT)]
Scalar = typing.Annotated[float, domain()]

PREVIOUS = tensor({"climb": "climb", "cruise": "climb", "descent": "cruise"}, over=SEGMENT)
SAME_SEGMENT = tensor({"climb": "climb", "cruise": "cruise", "descent": "descent"}, over=EXIT)


@system
class AircraftMission(metaclass=Interface):
    """A three-segment mass recurrence, usable in either boundary direction."""

    initial_mass: float = field()
    final_mass: float = field()
    mass_in: Tensor = field()
    mass_out: Tensor = field()
    burn_fraction: Tensor = field()
    fuel_burn: Tensor = field()
    interior: Tensor = field()
    boundary: Tensor = field()


@equation
def sequential_mass(
    mass_in: SegmentValues,
    mass_out: ExitValues,
    initial_mass: Scalar,
    interior: SegmentValues,
    boundary: SegmentValues,
) -> bool:
    """Connect each segment inlet to the previous segment exit."""
    return mass_in == interior * mass_out.sel(EXIT, PREVIOUS) + boundary * initial_mass


@equation
def segment_exit(mass_out: ExitValues, mass_in: SegmentValues, burn_fraction: ExitValues) -> bool:
    """Retain the fraction of aircraft mass not consumed as fuel."""
    return mass_out == (1.0 - burn_fraction) * mass_in.sel(SEGMENT, SAME_SEGMENT)


@equation
def fuel_consumption(fuel_burn: ExitValues, mass_in: SegmentValues, burn_fraction: ExitValues) -> bool:
    """Compute fuel consumed in each flight segment."""
    return fuel_burn == burn_fraction * mass_in.sel(SEGMENT, SAME_SEGMENT)


@equation
def mission_balance(initial_mass: Scalar, final_mass: Scalar, fuel_burn: ExitValues) -> bool:
    """Enforce total mass conservation across the mission."""
    return final_mass == initial_mass - fuel_burn.sum(EXIT)


mission_implementation = Implementation(
    AircraftMission, [sequential_mass, segment_exit, fuel_consumption, mission_balance]
)
