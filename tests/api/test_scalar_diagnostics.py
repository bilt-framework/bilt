"""Internal scalar diagnostics reuse original inputs and preserve observation provenance."""

from typing import Annotated

import pytest

from bilt import PYTHON_BACKEND, Implementation, Interface, Quantity, equation, field, system
from bilt.core._system._scalar_diagnostics import collect_operating_values, evaluate_scalar_product, lower_scalar_values
from bilt.units import kilogram
from bilt.units.dimensions import MASS

Mass = Annotated[Quantity, MASS]


@system
class Balance(metaclass=Interface):
    inlet: Mass = field()
    intermediate: Mass = field()
    outlet: Mass = field()
    unrelated: Mass = field()


@equation
def first(inlet: Mass, intermediate: Mass) -> bool:
    return intermediate == inlet


@equation
def second(intermediate: Mass, outlet: Mass) -> bool:
    return outlet == intermediate


def test_collects_computed_values_without_using_observations_as_inputs() -> None:
    implementation = Implementation(Balance, [first, second])
    inputs = {"inlet": 3.0 * kilogram}
    observed = {"intermediate": 2.0 * kilogram}
    values, sources, errors = collect_operating_values(
        implementation, inputs, {"intermediate", "outlet"}, observed, PYTHON_BACKEND
    )
    assert not errors
    assert values["outlet"] == 3.0 * kilogram
    assert values["intermediate"] == 2.0 * kilogram
    assert sources["inlet"] == "input"
    assert sources["intermediate"] == "observation"
    assert sources["outlet"] == "computed"


def test_no_compute_retains_missing_diagnostics() -> None:
    implementation = Implementation(Balance, [first, second])
    values, sources, errors = collect_operating_values(
        implementation, {"inlet": 3.0 * kilogram}, {"outlet"}, None, PYTHON_BACKEND, compute_missing=False
    )
    assert "outlet" not in values
    assert sources == {"inlet": "input"}
    assert errors == {"outlet": "Additional computation disabled."}


def test_duplicate_observations_are_rejected() -> None:
    implementation = Implementation(Balance, [first, second])
    with pytest.raises(ValueError, match="duplicate solver inputs"):
        collect_operating_values(
            implementation, {"inlet": 3.0 * kilogram}, {"outlet"}, {"inlet": 2.0 * kilogram}, PYTHON_BACKEND
        )


def test_lowering_and_scalar_product_use_coherent_values() -> None:
    implementation = Implementation(Balance, [first, second])
    lowered = lower_scalar_values(implementation, "diagnostic", {"inlet": 3.0 * kilogram, "outlet": 2.0 * kilogram})
    assert lowered == {"inlet": 3.0, "outlet": 2.0}
    assert evaluate_scalar_product(("inlet", "outlet"), lowered) == pytest.approx(6.0)
    with pytest.raises(ValueError, match="Non-finite product"):
        evaluate_scalar_product(("x",), {"x": float("inf")})
