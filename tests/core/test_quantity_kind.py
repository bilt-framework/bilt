"""Quantity semantics are distinct from dimensions and solver compatibility."""

from typing import Annotated

import pytest

from bilt import Implementation, Interface, Quantity, QuantityTensor, Tensor, equation, field, system, transform
from bilt.core._errors import BiltPortDeclarationError
from bilt.core._port_declaration import port_declarations
from bilt.core._quantity_kind import QuantityKind
from bilt.symbolic._domains import Domain
from bilt.units import joule
from bilt.units.dimensions import ABSOLUTE, ENERGY, MASS, TEMPERATURE

KINETIC = QuantityKind("mechanics.kinetic_energy", ENERGY)
POTENTIAL = QuantityKind("mechanics.potential_energy", ENERGY)
Kinetic = Annotated[Quantity, KINETIC]
Potential = Annotated[Quantity, POTENTIAL]
type KineticAlias = Kinetic
Energy = Annotated[Quantity, ENERGY]


@system
class EnergyStore(metaclass=Interface):
    kinetic: Kinetic = field()
    potential: Potential = field()


@equation
def equal_energy(kinetic: KineticAlias, potential: Energy) -> bool:
    return kinetic == potential


def test_distinct_quantity_kinds_do_not_change_dimensional_compatibility() -> None:
    declarations = EnergyStore.__bilt_port_declarations__
    assert declarations["kinetic"].dimensionality == ENERGY
    assert equal_energy.__bilt_port_declarations__["kinetic"].dimensionality == ENERGY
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


def test_explicit_matching_dimension_remains_supported() -> None:
    declaration = port_declarations("Store", {"e": Annotated[Quantity, ENERGY, KINETIC]})["e"]
    assert declaration.dimensionality == ENERGY
    assert declaration.quantity_kind == KINETIC


def test_kind_only_annotation_on_transform() -> None:
    @transform
    def unchanged(e: Kinetic) -> Kinetic:
        return e

    declarations = unchanged.__bilt_port_declarations__
    for name in ("e", "unchanged"):
        assert declarations[name].dimensionality == ENERGY
        assert declarations[name].quantity_kind == KINETIC


def test_kind_only_tensor_annotation_preserves_domain() -> None:
    domain = Domain.scalar()
    annotation = Annotated[QuantityTensor, KINETIC, domain]
    declaration = port_declarations("Store", {"e": annotation}, system_boundary=True)["e"]
    assert declaration.dimensionality == ENERGY
    assert declaration.quantity_kind == KINETIC
    assert declaration.over_a_domain
    assert declaration.required_domain == domain


def test_kind_only_absolute_annotation() -> None:
    temperature = QuantityKind("thermodynamics.temperature", TEMPERATURE)
    annotation = Annotated[Quantity, temperature, ABSOLUTE]
    declaration = port_declarations("Store", {"t": annotation})["t"]
    assert declaration.dimensionality == TEMPERATURE
    assert declaration.quantity_kind == temperature
    assert declaration.absolute


@pytest.mark.parametrize("annotation", (Annotated[float, KINETIC], Annotated[Tensor, KINETIC]))
def test_kind_only_annotation_requires_quantity_base(annotation: object) -> None:
    with pytest.raises(BiltPortDeclarationError):
        port_declarations("Bad", {"e": annotation})


def test_duplicate_kind_only_annotations_rejected() -> None:
    with pytest.raises(BiltPortDeclarationError, match="more than one quantity kind"):
        port_declarations("Bad", {"e": Annotated[Quantity, KINETIC, POTENTIAL]})
