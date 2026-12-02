"""Arora's tension/compression spring design: the lightest spring that meets four requirements.

    minimize    mass
    subject to  D^3 N / (71785 d^4) >= 1                                   minimum deflection
                (4 D^2 - d D) / (12566 (D d^3 - d^4)) + 1 / (5108 d^2) <= 1  shear stress
                140.45 d / (D^2 N) >= 1                                     surge frequency
                D + d <= 1.5                                                outer diameter
                0.05 <= d <= 2,  0.25 <= D <= 1.3,  2 <= N <= 15

over wire diameter d, coil diameter D and active coils N, with lengths in inches (Arora,
1989). The published coefficients carry units they don't state, which the constants
below make explicit. The benchmark minimizes (N + 2) D d^2, which is proportional to
the spring's mass; here the spring's own `mass` is the objective.

A design is a spring with requirements, so `spring` is a field, and the requirements
are inequalities on its ports. N is treated as continuous, as in the benchmark.
"""

from bilt_proposals import equation

from bilt import Implementation, Interface, field, system
from bilt.units import inch
from examples.mechanics._helical_spring import HelicalSpring

DEFLECTION_COEFFICIENT = 71785.0 / (1.0 * inch)
TORSION_COEFFICIENT = 12566.0 / (1.0 * inch) ** 2
DIRECT_SHEAR_COEFFICIENT = 5108.0 / (1.0 * inch) ** 2
SURGE_COEFFICIENT = 140.45 * inch


@system
class SpringDesign(metaclass=Interface):
    """A helical spring designed to Arora's requirements."""

    spring: HelicalSpring = field()


@equation
def deflection_is_sufficient(spring: HelicalSpring) -> bool:
    """The spring deflects at least the minimum under load."""
    d = spring.wire_diameter
    coil = spring.coil_diameter
    n = spring.active_coils
    return coil**3 * n / (DEFLECTION_COEFFICIENT * d**4) >= 1.0


@equation
def shear_stress_is_allowable(spring: HelicalSpring) -> bool:
    """Torsional and direct shear stress together stay within the allowable stress."""
    d = spring.wire_diameter
    coil = spring.coil_diameter
    torsion = (4.0 * coil**2 - d * coil) / (TORSION_COEFFICIENT * (coil * d**3 - d**4))
    direct = 1.0 / (DIRECT_SHEAR_COEFFICIENT * d**2)
    return torsion + direct <= 1.0


@equation
def surge_frequency_is_sufficient(spring: HelicalSpring) -> bool:
    """The spring's surge frequency is high enough to avoid resonance."""
    d = spring.wire_diameter
    coil = spring.coil_diameter
    n = spring.active_coils
    return SURGE_COEFFICIENT * d / (coil**2 * n) >= 1.0


@equation
def outer_diameter_is_at_most_1_5_inches(spring: HelicalSpring) -> bool:
    """The spring fits its housing."""
    return spring.outer_diameter <= 1.5 * inch


@equation
def wire_diameter_is_between_0_05_and_2_inches(spring: HelicalSpring) -> bool:
    """Wire is made in diameters from 0.05 in to 2 in."""
    return 0.05 * inch <= spring.wire_diameter <= 2.0 * inch


@equation
def coil_diameter_is_between_0_25_and_1_3_inches(spring: HelicalSpring) -> bool:
    """The coil diameter lies in [0.25 in, 1.3 in]."""
    return 0.25 * inch <= spring.coil_diameter <= 1.3 * inch


@equation
def active_coils_are_between_2_and_15(spring: HelicalSpring) -> bool:
    """The spring has 2 to 15 active coils."""
    return 2.0 <= spring.active_coils <= 15.0


arora_spring_design = Implementation(
    SpringDesign,
    [
        deflection_is_sufficient,
        shear_stress_is_allowable,
        surge_frequency_is_sufficient,
        outer_diameter_is_at_most_1_5_inches,
        wire_diameter_is_between_0_05_and_2_inches,
        coil_diameter_is_between_0_25_and_1_3_inches,
        active_coils_are_between_2_and_15,
    ],
)
