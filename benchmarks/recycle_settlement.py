"""Bounded cold evaluation of the recycle fixture with dependency work counters."""

# ruff: noqa: INP001 - standalone benchmark companion

import dataclasses
import typing
from collections import Counter

import numpy as np
from recycle_settlement_models import (
    FLOW,
    CarbonLoop,
    RWGSProcess,
    build_carbon_loop,
    build_process,
    carbon_inputs,
    process_inputs,
)
from structural_search import instrument

from bilt import QuantityTensor

if typing.TYPE_CHECKING:
    from collections.abc import Callable

    from bilt import Implementation, Quantity

MATCHING_BUDGET = 100
RESOLUTION_BUDGET = 2_000
EXPECTED: dict[str, float | list[float]] = {
    "reactor_co2": 80 / 3,
    "rwgs_extent": 32 / 3,
    "changes": [8 / 3, 32 / 3, -40 / 3, -64 / 3, 16],
    "outlet": [8 / 3, 32 / 3, 40 / 3, 128 / 3, 16],
    "product": [0, 32 / 3, 0, 64 / 3, 0],
}


@dataclasses.dataclass
class RecycleSettlementTrial:
    """One fresh model and request, with a bounded dependency traversal."""

    embedded: bool
    output: str
    implementation: Implementation
    evaluate: Callable[[], Quantity]
    result: Quantity | None = None
    counts: Counter[str] = dataclasses.field(default_factory=Counter)
    checked: bool = False

    @classmethod
    def prepare(cls, *, embedded: bool, output: str) -> typing.Self:
        """Prepare fresh implementations and input tensors outside timing."""
        if embedded:
            process_values = process_inputs()
            return cls(embedded, output, build_process(), lambda: getattr(RWGSProcess(**process_values), output))
        carbon_values = carbon_inputs()
        return cls(embedded, output, build_carbon_loop(), lambda: getattr(CarbonLoop(**carbon_values), output))

    def analyse(self) -> None:
        """Evaluate the public field while bounding structural work."""
        resources, self.counts = instrument("scc", matching_budget=MATCHING_BUDGET, resolution_budget=RESOLUTION_BUDGET)
        with resources, self.implementation:
            self.result = self.evaluate()

    def check(self) -> dict[str, object]:
        """Require every request to match its independent analytical reference."""
        if self.result is None:
            message = f"Expected a calculated result for {self.output!r}."
            raise AssertionError(message)
        converted = self.result.convert_to(FLOW)
        value = converted.values if isinstance(converted, QuantityTensor) else float(converted.value)
        np.testing.assert_allclose(value, EXPECTED[self.output], rtol=1e-9, atol=1e-9)
        self.checked = True
        return {
            "status": "solved",
            "embedded": self.embedded,
            "output": self.output,
            "matching_budget": MATCHING_BUDGET,
            "resolution_budget": RESOLUTION_BUDGET,
            "matching_attempts": self.counts["execution_matching_calls"],
            "resolution_entries": self.counts["dependency_resolution_entries"],
            "planning_rejections": self.counts["planning_rejections"],
        }

    def close(self) -> None:
        """The analysis context owns all trial resources."""
