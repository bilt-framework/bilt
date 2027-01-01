"""End-to-end identification from generated dimensional bases."""

from fractions import Fraction

import pytest

from bilt.errors import BiltPreviewError
from bilt.units.dimensions import ENERGY, LENGTH, MASS, TIME
from bilt.verification import assess_property_independence, synthesize_constitutive
from bilt.verification.properties import BoundaryValue, DifferentialIdentity, Even

DIMENSIONS = {"m": MASS, "v": LENGTH / TIME}
TARGETS = {"e": ENERGY, "p": MASS * LENGTH / TIME}
IDENTITY = DifferentialIdentity("e", "v", "p", ("m",))
INERTIA = DifferentialIdentity("p", "v", "m", ("m",))


def test_newtonian_synthesis() -> None:
    result = synthesize_constitutive(DIMENSIONS, TARGETS, (IDENTITY, INERTIA), preview=True)
    assert tuple((term.quantity, term.monomial) for term in result.terms) == (
        ("e", ("m", "v", "v")),
        ("p", ("m", "v")),
    )
    solution = result.identification.equality_solution
    assert solution is not None
    assert solution.status == "identified"
    assert solution.particular is not None
    coefficients = dict(zip(solution.parameters, solution.particular, strict=True))
    assert {(term.quantity, term.monomial): coefficients[term.coefficient] for term in result.terms} == {
        ("e", ("m", "v", "v")): Fraction(1, 2),
        ("p", ("m", "v")): Fraction(1),
    }
    assert assess_property_independence(result.identification, preview=True).minimal_subset == (0, 1)


def test_underdetermined_family() -> None:
    report = synthesize_constitutive(DIMENSIONS, TARGETS, (IDENTITY,), preview=True).identification
    assert report.equality_solution is not None
    assert report.equality_solution.status == "underdetermined"
    assert report.equality_solution.degrees_of_freedom == 1
    assert report.equality_solution.directions == ((Fraction(1), Fraction(2)),)


def test_inconsistent_family() -> None:
    zero_momentum = BoundaryValue("p", (("m", 1), ("v", 1)), 0)
    report = synthesize_constitutive(DIMENSIONS, TARGETS, (INERTIA, zero_momentum), preview=True).identification
    assert report.equality_solution is not None
    assert report.equality_solution.status == "inconsistent"


def test_empty_basis_is_not_identified() -> None:
    result = synthesize_constitutive({"m": MASS}, {"e": ENERGY}, (), preview=True)
    assert result.bases[0][1].status == "complete"
    assert result.identification.equality_solution is None


def test_one_sided_parity_is_unchecked() -> None:
    law = Even("e", "v", ("m",))
    result = synthesize_constitutive(DIMENSIONS, TARGETS, (law,), assumptions={"v": "nonnegative"}, preview=True)
    assert result.identification.unchecked_properties == (law,)


def test_preview_required() -> None:
    with pytest.raises(BiltPreviewError, match="mathematical_verification"):
        synthesize_constitutive(DIMENSIONS, TARGETS, ())
