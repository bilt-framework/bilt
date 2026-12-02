"""Bounded cold evaluation of the recycle fixture with dependency work counters."""

# ruff: noqa: INP001 - standalone benchmark companion

import typing

import numpy as np
from bounded_search import BoundedSearchTrial
from recycle_settlement_models import (
    FLOW,
    CarbonLoop,
    RWGSProcess,
    build_carbon_loop,
    build_process,
    carbon_inputs,
    process_inputs,
)

from bilt import QuantityTensor

if typing.TYPE_CHECKING:
    from bilt import Quantity

MATCHING_BUDGET = 100
RESOLUTION_BUDGET = 2_000
EXPECTED: dict[str, float | list[float]] = {
    "reactor_co2": 80 / 3,
    "rwgs_extent": 32 / 3,
    "changes": [8 / 3, 32 / 3, -40 / 3, -64 / 3, 16],
    "outlet": [8 / 3, 32 / 3, 40 / 3, 128 / 3, 16],
    "product": [0, 32 / 3, 0, 64 / 3, 0],
}


def prepare_recycle_trial(*, embedded: bool, output: str) -> BoundedSearchTrial[Quantity]:
    """Prepare a fresh model, inputs and independent numerical check outside timing."""
    if embedded:
        process_values = process_inputs()
        implementation = build_process()

        def evaluate_process() -> Quantity:
            return getattr(RWGSProcess(**process_values), output)

        evaluate = evaluate_process
    else:
        carbon_values = carbon_inputs()
        implementation = build_carbon_loop()

        def evaluate_carbon() -> Quantity:
            return getattr(CarbonLoop(**carbon_values), output)

        evaluate = evaluate_carbon

    def verify(result: Quantity) -> dict[str, object]:
        converted = result.convert_to(FLOW)
        value = converted.values if isinstance(converted, QuantityTensor) else float(converted.value)
        np.testing.assert_allclose(value, EXPECTED[output], rtol=1e-9, atol=1e-9)
        return {"embedded": embedded, "output": output}

    return BoundedSearchTrial(
        implementation=implementation,
        evaluate=evaluate,
        verify=verify,
        matching_budget=MATCHING_BUDGET,
        resolution_budget=RESOLUTION_BUDGET,
    )
