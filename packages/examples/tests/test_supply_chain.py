import typing

import numpy as np
import pytest
from examples.supply_chain import CUSTOMER, ROUTE, SUPPLIER, SupplyChain, supply_chain_implementation

from bilt import JAX_BACKEND, PYTHON_BACKEND, tensor

if typing.TYPE_CHECKING:
    from bilt._backend import Backend


@pytest.mark.parametrize("backend", (PYTHON_BACKEND, JAX_BACKEND), ids=("python", "jax"))
def test_many_to_many_allocation(backend: Backend) -> None:
    with backend, supply_chain_implementation:
        model = SupplyChain(
            demand=tensor({"A": 100.0, "B": 60.0}, over=CUSTOMER),
            share=tensor({"north_A": 0.7, "north_B": 0.25, "south_A": 0.3, "south_B": 0.75}, over=ROUTE),
            production_intensity=tensor({"north": 2.0, "south": 3.0}, over=SUPPLIER),
            transport_intensity=tensor({"north_A": 0.1, "north_B": 0.2, "south_A": 0.3, "south_B": 0.4}, over=ROUTE),
        )
        np.testing.assert_allclose(model.shipment.values, [70.0, 15.0, 30.0, 45.0], rtol=1e-6)
        np.testing.assert_allclose(model.supplied.values, [85.0, 75.0], rtol=1e-6)
        np.testing.assert_allclose(model.delivered.values, [100.0, 60.0], rtol=1e-6)
        np.testing.assert_allclose(model.customer_emissions.values, [246.0, 186.0], rtol=1e-6)
        assert model.total_emissions == pytest.approx(432.0, rel=1e-6)
