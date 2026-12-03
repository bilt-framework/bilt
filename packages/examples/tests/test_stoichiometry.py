import typing

import numpy as np
import pytest
from examples.stoichiometry import (
    COEFFICIENTS,
    HEAT_OF_REACTION,
    MOLAR_CP,
    REACTION,
    REFERENCE_TEMPERATURE,
    SPECIES,
    Combustor,
    combustor_implementation,
)

from bilt import JAX_BACKEND, PYTHON_BACKEND, coordinate_axis, tensor

if typing.TYPE_CHECKING:
    from bilt._backend import Backend

SPECIES_ORDER = ("CH4", "H2", "O2", "N2", "CO2", "H2O")


@pytest.mark.parametrize("backend", (PYTHON_BACKEND, JAX_BACKEND), ids=("python", "jax"))
@pytest.mark.parametrize(
    ("hydrogen", "methane_conversion", "hydrogen_conversion"),
    ((0.0, 1.0, 1.0), (1.0, 1.0, 1.0), (1.0, 0.75, 0.5)),
    ids=("methane", "blend", "partial-conversion"),
)
def test_combustor(
    backend: Backend, hydrogen: float, methane_conversion: float, hydrogen_conversion: float
) -> None:
    oxygen = 4.0
    nitrogen = 3.76 * oxygen
    inlet = {"CH4": 1.0, "H2": hydrogen, "O2": oxygen, "N2": nitrogen, "CO2": 0.0, "H2O": 0.0}
    conversion = {"methane": methane_conversion, "hydrogen": hydrogen_conversion}
    methane_extent = methane_conversion
    hydrogen_extent = hydrogen * hydrogen_conversion
    expected = {
        "CH4": 1.0 - methane_extent,
        "H2": hydrogen - hydrogen_extent,
        "O2": oxygen - 2.0 * methane_extent - 0.5 * hydrogen_extent,
        "N2": nitrogen,
        "CO2": methane_extent,
        "H2O": 2.0 * methane_extent + hydrogen_extent,
    }
    heat = 802_300.0 * methane_extent + 241_800.0 * hydrogen_extent
    inlet_temperature = 500.0
    cp = dict(zip(SPECIES_ORDER, MOLAR_CP.values.tolist(), strict=True))
    sensible_in = sum(inlet[name] * cp[name] for name in SPECIES_ORDER) * (
        inlet_temperature - REFERENCE_TEMPERATURE
    )
    capacity_out = sum(expected[name] * cp[name] for name in SPECIES_ORDER)
    with backend, combustor_implementation:
        model = Combustor(
            inlet=tensor(inlet, over=SPECIES),
            conversion=tensor(conversion, over=REACTION),
            coefficients=COEFFICIENTS,
            heat_of_reaction=HEAT_OF_REACTION,
            molar_cp=MOLAR_CP,
            inlet_temperature=inlet_temperature,
        )
        assert model.outlet.coordinate_axes == (coordinate_axis(SPECIES, SPECIES_ORDER),)
        actual = np.asarray(model.outlet.values)
        np.testing.assert_allclose(actual, list(expected.values()), rtol=1e-6, atol=1e-6)
        assert model.heat_release == pytest.approx(heat, rel=1e-6)
        assert model.outlet_temperature == pytest.approx(
            REFERENCE_TEMPERATURE + (sensible_in + heat) / capacity_out, rel=1e-6
        )

    # Independent atom balances (carbon, hydrogen, oxygen, nitrogen).
    atoms = {
        "C": [1, 0, 0, 0, 1, 0],
        "H": [4, 2, 0, 0, 0, 2],
        "O": [0, 0, 2, 0, 2, 1],
        "N": [0, 0, 0, 2, 0, 0],
    }
    for counts in atoms.values():
        assert np.dot(counts, actual) == pytest.approx(np.dot(counts, list(inlet.values())), rel=1e-6)
    tolerance = 1e-6
    assert np.all(actual >= -tolerance)
