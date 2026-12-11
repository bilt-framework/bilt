"""Preview declarations are importable and do not alter ordinary model solving."""

from typing import Annotated

from bilt import Implementation, Interface, Quantity, equation, field, system
from bilt.units import joule
from bilt.units.dimensions import ENERGY
from bilt.verification.properties import BoundaryValue, DifferentialIdentity, NonNegative, QuantityKind

Kinetic = Annotated[Quantity, QuantityKind("mechanics.kinetic_energy", ENERGY)]
KINETIC = QuantityKind("mechanics.kinetic_energy", ENERGY)
Energy = Annotated[Quantity, ENERGY]


@system
class Store(metaclass=Interface):
    e: Kinetic = field()
    supplied: Energy = field()


@equation
def balance(e: Energy, supplied: Energy) -> bool:
    return e == supplied


def test_semantic_declarations_do_not_change_solving() -> None:
    with Implementation(Store, [balance]):
        assert Store(supplied=2.0 * joule).e == 2.0 * joule
    assert Store.__bilt_port_declarations__["e"].quantity_kind == KINETIC


def test_property_declarations_are_inert() -> None:
    property_ = NonNegative(KINETIC)
    assert property_.quantity == KINETIC
    assert DifferentialIdentity("e", "v", "p", ("m",)).held_constant == ("m",)
    assert BoundaryValue("e", (("v", 0),), 0).at == (("v", 0),)
