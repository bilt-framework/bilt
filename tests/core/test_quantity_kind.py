"""Quantity semantics are distinct from dimensions and solver compatibility."""

from typing import Annotated

import pytest

from bilt import Implementation, Interface, Quantity, equation, field, system
from bilt.core._errors import BiltPortDeclarationError
from bilt.core._port_declaration import port_declarations
from bilt.core._quantity_kind import QuantityKind
from bilt.units import joule
from bilt.units.dimensions import ENERGY, MASS

KINETIC = QuantityKind("mechanics.kinetic_energy", ENERGY)
POTENTIAL = QuantityKind("mechanics.potential_energy", ENERGY)
Kinetic = Annotated[Quantity, ENERGY, KINETIC]
Potential = Annotated[Quantity, ENERGY, POTENTIAL]
Energy = Annotated[Quantity, ENERGY]


@system
class EnergyStore(metaclass=Interface):
    kinetic: Kinetic = field()
    potential: Potential = field()


@equation
def equal_energy(kinetic: Energy, potential: Energy) -> bool:
    return kinetic == potential


def test_distinct_quantity_kinds_do_not_change_dimensional_compatibility() -> None:
    declarations = EnergyStore.__bilt_port_declarations__
    assert declarations["kinetic"].quantity_kind == KINETIC
    assert declarations["potential"].quantity_kind == POTENTIAL
    assert KINETIC != POTENTIAL
    assert declarations["kinetic"] == declarations["potential"]
    with Implementation(EnergyStore, [equal_energy]):
        assert EnergyStore(kinetic=10.0 * joule).potential == 10.0 * joule


def test_quantity_kind_requires_matching_dimension() -> None:
    with pytest.raises(BiltPortDeclarationError, match="requires dimensionality"):
        port_declarations("Bad", {"energy": Annotated[Quantity, MASS, KINETIC]})


def test_duplicate_quantity_kinds_rejected() -> None:
    with pytest.raises(BiltPortDeclarationError, match="more than one quantity kind"):
        port_declarations("Bad", {"energy": Annotated[Quantity, ENERGY, KINETIC, POTENTIAL]})


def test_unannotated_semantics_remain_unknown() -> None:
    assert port_declarations("Ordinary", {"energy": Energy})["energy"].quantity_kind is None
