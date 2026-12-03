"""Three-mode Prandtl lifting-line collocation for a planar wing."""

import math
import typing

from bilt import Implementation, Interface, Tensor, axis, domain, equation, field, system, tensor

STATION = axis("span_station")
MODE = axis("fourier_mode")
StationValues = typing.Annotated[Tensor, domain(STATION)]
ModeValues = typing.Annotated[Tensor, domain(MODE)]
Kernel = typing.Annotated[Tensor, domain(STATION, MODE)]

STATION_FOR_MODE = tensor({1: "left", 2: "centre", 3: "right"}, over=MODE)


@system
class LiftingLine(metaclass=Interface):
    """Linear Fourier collocation with explicit profile and induced angles."""

    coefficient: Tensor = field()
    effective_angle: Tensor = field()
    geometric_angle: Tensor = field()
    profile_kernel: Tensor = field()
    induced_kernel: Tensor = field()
    mode_number: Tensor = field()
    aspect_ratio: float = field()
    lift_coefficient: float = field()
    induced_drag_coefficient: float = field()


@equation
def section_lift(effective_angle: StationValues, profile_kernel: Kernel, coefficient: ModeValues) -> bool:
    """Relate sectional lift to effective angle of attack."""
    return effective_angle == (profile_kernel * coefficient).sum(MODE)


@equation
def downwash(
    effective_angle: StationValues, geometric_angle: StationValues, induced_kernel: Kernel, coefficient: ModeValues
) -> bool:
    """Enforce collocation equations with a one-to-one station-to-mode row label."""
    return effective_angle.sel(STATION, STATION_FOR_MODE) == (
        geometric_angle - (induced_kernel * coefficient).sum(MODE)
    ).sel(STATION, STATION_FOR_MODE)


@equation
def wing_lift(lift_coefficient: float, aspect_ratio: float, coefficient: Tensor) -> bool:
    """Calculate total lift from the first Fourier mode."""
    return lift_coefficient == math.pi * aspect_ratio * coefficient.sel(MODE, 1)


@equation
def induced_drag(
    induced_drag_coefficient: float, aspect_ratio: float, mode_number: Tensor, coefficient: Tensor
) -> bool:
    """Calculate induced drag from all circulation modes."""
    return induced_drag_coefficient == math.pi * aspect_ratio * (mode_number * coefficient**2).sum(MODE)


lifting_line_implementation = Implementation(LiftingLine, [section_lift, downwash, wing_lift, induced_drag])
