"""RWGS reference from bilt-stoichiometry, with signed connector flows.

At 50% CO2 conversion, 80% CO selectivity, 50% CO2/H2 recycle and dry
H2/CO=2, fresh CO2=20 mol/s gives gross CO2=80/3, extents=(32/3, 8/3),
fresh H2=128/3, product CO=32/3 and product H2=64/3. The exact reference
follows from elemental balance and the prescribed conversion/recovery rules.

The data and contraction tests are executable today. The plant tests specify
future connector behavior, not an alternative procedural solver.
"""

import numpy as np
import pytest
from bilt_proposals import ProposalNotImplementedError
from examples.chemical._chemistry import (
    ATOM_COUNTS,
    CO2_MASK,
    CO_MASK,
    COEFFICIENT_VALUES,
    COEFFICIENTS,
    H2_MASK,
    METHANATION_MASK,
    MOLAR_MASSES,
    RWGS_MASK,
    SPECIES_ORDER,
    STOICHIOMETRY,
    SYNGAS_MASK,
    reaction,
    species,
)
from examples.chemical._reaction_balance import ReactionBalance, reaction_balance

from bilt import QuantityTensor, dim, tensor
from bilt.units import UNITLESS, gram, mole, second

FLOW_UNIT = mole / second
FRESH = [0.0, 0.0, 20.0, 128 / 3, 0.0]
PRODUCT = [0.0, 32 / 3, 0.0, 64 / 3, 0.0]
WASTE = [8 / 3, 0.0, 20 / 3, 0.0, 16.0]
RECYCLE = [0.0, 0.0, 20 / 3, 64 / 3, 0.0]
CHANGES = [8 / 3, 32 / 3, -40 / 3, -64 / 3, 16.0]


def test_reactions_conserve_atoms_and_mass() -> None:
    assert all(set(column) <= set(SPECIES_ORDER) for column in STOICHIOMETRY.values())
    matrix = np.asarray(COEFFICIENT_VALUES)
    np.testing.assert_array_equal(matrix, [[0, 1], [1, 0], [-1, -1], [-1, -4], [1, 2]])
    atoms = np.asarray(ATOM_COUNTS)
    np.testing.assert_array_equal(atoms @ matrix, np.zeros((3, 2)))
    masses = MOLAR_MASSES.convert_to(gram / mole).values
    np.testing.assert_allclose(masses @ matrix, np.zeros(2), atol=1e-12)


def test_stoichiometric_contraction() -> None:
    with reaction_balance:
        balance = ReactionBalance(
            coefficients=COEFFICIENTS, extent_rates=tensor([32 / 3, 8 / 3], over=reaction, unit=FLOW_UNIT)
        )
        np.testing.assert_allclose(balance.changes.convert_to(FLOW_UNIT).values, CHANGES)


def test_stoichiometric_contraction_broadcasts() -> None:
    scenario = dim("scenario")
    with reaction_balance:
        balance = ReactionBalance(
            coefficients=COEFFICIENTS,
            extent_rates=tensor([[32 / 3, 8 / 3], [64 / 3, 16 / 3]], over=(scenario, reaction), unit=FLOW_UNIT),
        )
        result = balance.changes.convert_to(FLOW_UNIT)
    assert set(result.domain.dims) == {scenario, species}
    values = np.transpose(result.values, [result.domain.dims.index(scenario), result.domain.dims.index(species)])
    np.testing.assert_allclose(values, np.stack((np.asarray(CHANGES), np.asarray(CHANGES) * 2)))


@pytest.mark.xfail(
    raises=ProposalNotImplementedError, reason="tensor flow connectors and scoped child implementations are proposed"
)
@pytest.mark.parametrize("inverse", (False, True))
def test_connected_rwgs_plant(inverse: bool) -> None:
    from examples.chemical._reactor import Reactor, conversion_reactor  # noqa: PLC0415
    from examples.chemical._rwgs_plant import RWGSPlant, rwgs_plant  # noqa: PLC0415
    from examples.chemical._separator import Separator, ideal_separator  # noqa: PLC0415

    reactor = Reactor(
        coefficients=COEFFICIENTS,
        co2_mask=CO2_MASK,
        rwgs_mask=RWGS_MASK,
        methanation_mask=METHANATION_MASK,
        conversion=0.5 * UNITLESS,
        selectivity=0.8 * UNITLESS,
    )
    recovery = {"CO2": 0.5, "H2": 0.5}
    separator = Separator(
        recycle_fraction=tensor([recovery.get(name, 0.0) for name in SPECIES_ORDER], over=species, unit=UNITLESS),
        product_mask=SYNGAS_MASK,
    )
    if inverse:
        plant = RWGSPlant(
            reactor=reactor,
            separator=separator,
            co2_mask=CO2_MASK,
            h2_mask=H2_MASK,
            co_mask=CO_MASK,
            syngas_ratio=2.0 * UNITLESS,
            product_co=(32 / 3) * FLOW_UNIT,
        )
    else:
        plant = RWGSPlant(
            reactor=reactor,
            separator=separator,
            co2_mask=CO2_MASK,
            h2_mask=H2_MASK,
            co_mask=CO_MASK,
            syngas_ratio=2.0 * UNITLESS,
            fresh_co2=20.0 * FLOW_UNIT,
        )

    def values(flow: QuantityTensor) -> np.ndarray:
        return flow.convert_to(FLOW_UNIT).values

    with rwgs_plant, conversion_reactor, ideal_separator:
        assert plant.fresh_co2.convert_to(FLOW_UNIT).value == pytest.approx(20.0)
        assert plant.product_co.convert_to(FLOW_UNIT).value == pytest.approx(32 / 3)
        assert plant.fresh_h2.convert_to(FLOW_UNIT).value == pytest.approx(128 / 3)
        fresh = values(plant.fresh.molar_flow)
        product = values(plant.product.molar_flow)
        waste = values(plant.waste.molar_flow)
        recycle = values(plant.separator.recycle.molar_flow)
        np.testing.assert_allclose(fresh, FRESH, atol=1e-10)
        np.testing.assert_allclose(product, -np.asarray(PRODUCT), atol=1e-10)
        np.testing.assert_allclose(waste, -np.asarray(WASTE), atol=1e-10)
        np.testing.assert_allclose(recycle, -np.asarray(RECYCLE), atol=1e-10)
        np.testing.assert_allclose(values(plant.reactor.changes), CHANGES, atol=1e-10)
        np.testing.assert_allclose(values(plant.reactor.inlet.molar_flow) + recycle, fresh, atol=1e-10)
        np.testing.assert_allclose(
            values(plant.reactor.outlet.molar_flow) + values(plant.separator.inlet.molar_flow),
            np.zeros(5),
            atol=1e-10,
        )
    np.testing.assert_allclose(np.asarray(ATOM_COUNTS) @ (fresh + product + waste), np.zeros(3), atol=1e-10)
