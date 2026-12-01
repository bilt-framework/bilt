"""Arora's spring design: evaluating a design, and finding the lightest spring.

Evaluating is exact. The design d = 0.055 in, D = 0.4 in, N = 12 meets every
requirement (deflection 0.768 / 0.65688 = 1.169 >= 1, shear stress 0.9215 <= 1, surge
frequency 4.023 >= 1, outer diameter 0.455 in <= 1.5 in). Its wire weighs
rho pi^2 / 4 x D d^2 (N + 2) = 7850 kg/m^3 x pi^2 / 4 x 0.01694 in^3, an inch being
0.0254 m exactly. The design d = 0.05 in, D = 0.25 in, N = 10 fails the deflection
requirement: 0.25^3 x 10 / (71785 x 0.05^4) = 0.3483.

Minimizing has no closed form, so the test compares to the published optimum at its
precision (Arora, 1989, as widely reproduced): d = 0.051689 in, D = 0.356718 in,
N = 11.28897, where the deflection and shear stress requirements are active and the
benchmark objective (N + 2) D d^2 is 0.0126652 in^3, so a steel spring weighs
7850 kg/m^3 x pi^2 / 4 x 0.0126652 in^3 = 4.020 g. Its outer diameter is 0.408406 in.

`examples.mechanics` uses proposed APIs (inequalities), so importing it raises
`ProposalNotImplementedError`. Each test imports it locally, so that the error marks
that test as an expected failure instead of stopping collection.
"""

import math

import pytest
from bilt_proposals import ContinuousUnknown, Minimize, ProposalNotImplementedError

from bilt.errors import BiltEvaluationError
from bilt.units import UNITLESS, gram, inch, kilogram, meter, pascal

STEEL_DENSITY = 7850.0 * kilogram / meter**3
STEEL_SHEAR_MODULUS = 79.3e9 * pascal
CUBIC_INCH_IN_CUBIC_METERS = 0.0254**3


@pytest.mark.xfail(raises=ProposalNotImplementedError, reason="examples.mechanics uses proposed APIs")
def test_evaluates_a_design() -> None:
    from examples.mechanics import (  # noqa: PLC0415
        HelicalSpring,
        SpringDesign,
        arora_spring_design,
        round_wire_helical_spring,
    )

    design = SpringDesign(
        spring=HelicalSpring(
            wire_diameter=0.055 * inch,
            coil_diameter=0.4 * inch,
            active_coils=12.0 * UNITLESS,
            shear_modulus=STEEL_SHEAR_MODULUS,
            density=STEEL_DENSITY,
        )
    )

    with arora_spring_design, round_wire_helical_spring:
        expected_mass = 7850.0 * math.pi**2 / 4.0 * 0.01694 * CUBIC_INCH_IN_CUBIC_METERS
        assert design.spring.mass.convert_to(kilogram).value == pytest.approx(expected_mass)
        assert design.spring.outer_diameter.convert_to(inch).value == pytest.approx(0.455)


@pytest.mark.xfail(raises=ProposalNotImplementedError, reason="examples.mechanics uses proposed APIs")
def test_a_design_that_fails_a_requirement_is_an_error() -> None:
    """With every port known, a requirement is a check, and a violated one names itself."""
    from examples.mechanics import (  # noqa: PLC0415
        HelicalSpring,
        SpringDesign,
        arora_spring_design,
        round_wire_helical_spring,
    )

    design = SpringDesign(
        spring=HelicalSpring(
            wire_diameter=0.05 * inch,
            coil_diameter=0.25 * inch,
            active_coils=10.0 * UNITLESS,
            shear_modulus=STEEL_SHEAR_MODULUS,
            density=STEEL_DENSITY,
        )
    )

    with (
        arora_spring_design,
        round_wire_helical_spring,
        pytest.raises(BiltEvaluationError, match="deflection_is_sufficient"),
    ):
        _ = design.spring.mass


@pytest.mark.xfail(
    raises=ProposalNotImplementedError, reason="inequalities, ContinuousUnknown and Minimize are proposed"
)
def test_finds_the_lightest_spring() -> None:
    """The objective is a child's port, marked by constructing the child."""
    from examples.mechanics import (  # noqa: PLC0415
        HelicalSpring,
        SpringDesign,
        arora_spring_design,
        round_wire_helical_spring,
    )

    design = SpringDesign(
        spring=HelicalSpring(
            wire_diameter=ContinuousUnknown(guess=0.06 * inch),
            coil_diameter=ContinuousUnknown(guess=0.4 * inch),
            active_coils=ContinuousUnknown(guess=10.0 * UNITLESS),
            shear_modulus=STEEL_SHEAR_MODULUS,
            density=STEEL_DENSITY,
            mass=Minimize(),
        )
    )

    with arora_spring_design, round_wire_helical_spring:
        assert design.spring.wire_diameter.convert_to(inch).value == pytest.approx(0.051689, abs=1e-6)
        assert design.spring.coil_diameter.convert_to(inch).value == pytest.approx(0.356718, abs=1e-5)
        assert design.spring.active_coils.convert_to(UNITLESS).value == pytest.approx(11.28897, abs=1e-4)
        assert design.spring.mass.convert_to(gram).value == pytest.approx(4.020, abs=1e-3)
        assert design.spring.outer_diameter.convert_to(inch).value == pytest.approx(0.408406, abs=1e-5)
