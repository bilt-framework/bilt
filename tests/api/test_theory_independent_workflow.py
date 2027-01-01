"""The same mathematical workflow works with arbitrary dimensioned field names."""

from fractions import Fraction
from typing import Annotated

from bilt import Implementation, Interface, Quantity, equation, field, system
from bilt.units.dimensions import DIMENSIONLESS, ENERGY, LENGTH, MASS, TIME
from bilt.verification import identify_constitutive, synthesize_constitutive, verify_properties
from bilt.verification.properties import DifferentialIdentity

Mass = Annotated[Quantity, MASS]
Velocity = Annotated[Quantity, LENGTH / TIME]
Energy = Annotated[Quantity, ENERGY]
Momentum = Annotated[Quantity, MASS * LENGTH / TIME]
Coefficient = Annotated[Quantity, DIMENSIONLESS]


@system
class RenamedModel(metaclass=Interface):
    z: Mass = field()
    x: Velocity = field()
    y: Energy = field()
    w: Momentum = field()


@equation
def stored(y: Energy, z: Mass, x: Velocity) -> bool:
    return y == 0.5 * z * x**2


@equation
def incorrect_stored(y: Energy, z: Mass, x: Velocity) -> bool:
    return y == z * x**2


@equation
def response(w: Momentum, z: Mass, x: Velocity) -> bool:
    return w == z * x


IDENTITY = DifferentialIdentity("y", "x", "w", ("z",))
INERTIA = DifferentialIdentity("w", "x", "z", ("z",))
STATE = frozenset({"z", "x"})


def test_renamed_verification() -> None:
    report = verify_properties(
        Implementation(RenamedModel, [stored, response]),
        (IDENTITY,),
        independent=STATE,
        assumptions={"z": "nonnegative"},
        counterexamples=True,
        preview=True,
    )
    assert report.all_proven
    assert report.results[0].source_equations == frozenset({"stored", "response"})


def test_renamed_wrong_coefficient_has_exact_witness() -> None:
    report = verify_properties(
        Implementation(RenamedModel, [incorrect_stored, response]),
        (IDENTITY,),
        independent=STATE,
        assumptions={"z": "nonnegative"},
        counterexamples=True,
        preview=True,
    )
    [result] = report.results
    assert result.status == "disproven"
    counterexample = result.counterexample
    assert counterexample is not None
    assert counterexample.validation is not None
    assert counterexample.validation.status == "violated"
    assert counterexample.witness is not None
    coordinates = dict(counterexample.witness.coordinates)
    assert coordinates["z"] >= 0
    assert counterexample.witness.residual == coordinates["z"] * coordinates["x"] != 0


@system
class RenamedFamily(metaclass=Interface):
    z: Mass = field()
    x: Velocity = field()
    y: Energy = field()
    w: Momentum = field()
    r: Coefficient = field()
    q: Coefficient = field()


@equation
def family_stored(y: Energy, r: Coefficient, z: Mass, x: Velocity) -> bool:
    return y == r * z * x**2


@equation
def family_response(w: Momentum, q: Coefficient, z: Mass, x: Velocity) -> bool:
    return w == q * z * x


def test_renamed_identification() -> None:
    model = Implementation(RenamedFamily, [family_stored, family_response])
    partial = identify_constitutive(
        model, (IDENTITY,), independent=STATE, parameters=frozenset({"r", "q"}), preview=True
    ).equality_solution
    assert partial is not None
    assert partial.status == "underdetermined"
    assert partial.degrees_of_freedom == 1
    [direction] = partial.directions
    coefficients = dict(zip(partial.parameters, direction, strict=True))
    assert coefficients["q"] == 2 * coefficients["r"]
    full = identify_constitutive(
        model, (IDENTITY, INERTIA), independent=STATE, parameters=frozenset({"r", "q"}), preview=True
    ).equality_solution
    assert full is not None
    assert full.status == "identified"
    assert full.particular is not None
    assert dict(zip(full.parameters, full.particular, strict=True)) == {"r": Fraction(1, 2), "q": Fraction(1)}


def test_renamed_synthesis() -> None:
    result = synthesize_constitutive(
        {"z": MASS, "x": LENGTH / TIME},
        {"y": ENERGY, "w": MASS * LENGTH / TIME},
        (IDENTITY, INERTIA),
        preview=True,
    )
    solution = result.identification.equality_solution
    assert solution is not None
    assert solution.status == "identified"
    assert solution.particular is not None
    coefficients = dict(zip(solution.parameters, solution.particular, strict=True))
    assert {(term.quantity, term.monomial): coefficients[term.coefficient] for term in result.terms} == {
        ("y", ("x", "x", "z")): Fraction(1, 2),
        ("w", ("x", "z")): Fraction(1),
    }
