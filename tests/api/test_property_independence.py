"""Property independence distinguishes sequential rank gain and essential laws."""

from fractions import Fraction

from bilt.verification import CoefficientSolution, ConstitutiveIdentification, assess_property_independence
from bilt.verification.properties import BoundaryValue, DifferentialIdentity


def test_redundancy_and_minimal_identifying_subset() -> None:
    identity = DifferentialIdentity("e", "v", "p", ("m",))
    at_rest = BoundaryValue("e", (("v", 0),), 0, ("m",))
    inertia = DifferentialIdentity("p", "v", "m", ("m",))
    first = (Fraction(2), Fraction(-1), Fraction())
    last = (Fraction(), Fraction(1), Fraction(-1))
    report = ConstitutiveIdentification(
        CoefficientSolution(("a", "b"), "identified", (Fraction(1, 2), Fraction(1)), constraints=(first, last)),
        checked_properties=(identity, at_rest, inertia),
        equality_constraints=((first,), (), (last,)),
    )
    result = assess_property_independence(report, preview=True)
    assert result.status == "identified"
    assert result.degrees_of_freedom == 0
    assert tuple(item.rank_gain for item in result.contributions) == (1, 0, 1)
    assert tuple(item.essential for item in result.contributions) == (True, False, True)
    assert result.minimal_subset == (0, 2)


def test_duplicate_laws_not_individually_essential() -> None:
    law = BoundaryValue("e", (("v", 0),), 0)
    row = (Fraction(1), Fraction())
    report = ConstitutiveIdentification(
        CoefficientSolution(("a",), "identified", (Fraction(),), constraints=(row, row)),
        checked_properties=(law, law),
        equality_constraints=((row,), (row,)),
    )
    result = assess_property_independence(report, preview=True)
    assert tuple(item.rank_gain for item in result.contributions) == (1, 0)
    assert not any(item.essential for item in result.contributions)
    assert result.minimal_subset == (0,)


def test_missing_provenance_is_unknown() -> None:
    report = ConstitutiveIdentification(
        CoefficientSolution(("a",), "identified", (Fraction(),), constraints=((Fraction(1), Fraction()),))
    )
    assert assess_property_independence(report, preview=True).status == "unknown"
