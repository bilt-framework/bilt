"""Signed conservation witness search retains independent coordinates."""

from fractions import Fraction
from typing import Annotated

from bilt import Implementation, Interface, Quantity, equation, field, system
from bilt.core._conservation_witness import search_conservation_witness
from bilt.core._mathematical_properties import Conservation
from bilt.core._property_verification import verify_bound_property
from bilt.units.dimensions import MASS, TIME

Flow = Annotated[Quantity, MASS / TIME]


@system
class Junction(metaclass=Interface):
    inlet: Flow = field()
    first: Flow = field()
    second: Flow = field()


@equation
def wrong_balance(inlet: Flow, first: Flow, second: Flow) -> bool:
    return inlet == first + 2 * second


@equation
def balance(inlet: Flow, first: Flow, second: Flow) -> bool:
    return inlet == first + second


LAW = Conservation((("inlet", 1), ("first", -1), ("second", -1)))
BOUNDARY = frozenset({"first", "second"})


def test_expand_dependent_flow_to_find_witness() -> None:
    model = Implementation(Junction, [wrong_balance])
    evidence = verify_bound_property(model, LAW, independent=BOUNDARY, assumptions={})
    result = search_conservation_witness(model, evidence, candidates={"first": (2,), "second": (3,)})
    assert result.residual is not None
    assert result.residual.coefficients == {("second",): Fraction(1)}
    assert result.source_equations == frozenset({"wrong_balance"})
    assert result.search is not None
    assert result.search.witness is not None
    assert result.search.witness.residual == Fraction(3)
    assert evidence.status == "unknown"


def test_proven_conservation_is_not_searched() -> None:
    model = Implementation(Junction, [balance])
    evidence = verify_bound_property(model, LAW, independent=BOUNDARY, assumptions={})
    result = search_conservation_witness(model, evidence)
    assert result.search is None
    assert result.reason == "Conservation already proven."


def test_underdetermined_boundary_does_not_fabricate_witness() -> None:
    model = Implementation(Junction, [wrong_balance])
    evidence = verify_bound_property(model, LAW, independent=frozenset({"first"}), assumptions={})
    result = search_conservation_witness(model, evidence)
    assert result.search is None
    assert result.reason
