"""Exact coefficient and limitation checks for scalar engineering examples."""

from fractions import Fraction

from examples.engineering_verification import elasticity, mechanics, resistor, thermal_link, viscous_shear

from bilt.verification import assess_coefficient_region, assess_property_independence


def test_mechanics() -> None:
    result = mechanics()
    solution = result.identification.equality_solution
    assert solution is not None
    assert solution.status == "identified"
    assert solution.particular == (Fraction(1, 2), Fraction(1))
    assert assess_property_independence(result.identification, preview=True).minimal_subset == (0, 1)


def test_elasticity() -> None:
    result = elasticity()
    solution = result.identification.equality_solution
    assert solution is not None
    assert solution.status == "identified"
    assert solution.particular == (Fraction(), Fraction(), Fraction(1, 2), Fraction(), Fraction(1), Fraction())


def test_viscous_shear() -> None:
    solution = viscous_shear().identification.equality_solution
    assert solution is not None
    assert solution.particular == (Fraction(1),)
    assert solution.status == "identified"


def test_thermal_link() -> None:
    solution = thermal_link().identification.equality_solution
    assert solution is not None
    assert solution.particular == (Fraction(1),)
    assert solution.status == "identified"


def test_resistor_power_requires_an_additional_law() -> None:
    result = resistor()
    solution = result.identification.equality_solution
    assert solution is not None
    assert solution.status == "underdetermined"
    assert solution.degrees_of_freedom == 1
    region = assess_coefficient_region(result.identification, preview=True)
    assert region.status == "feasible"
    assert not region.unique
    assert region.bounds[0].lower == Fraction()
    assert region.bounds[0].upper is None
    assert region.bounds[1].lower == region.bounds[1].upper == Fraction(1)


def test_incomplete_physics_leaves_freedom() -> None:
    for example in (mechanics, elasticity, viscous_shear, resistor, thermal_link):
        solution = example(complete=False).identification.equality_solution
        assert solution is not None
        assert solution.status == "underdetermined"
