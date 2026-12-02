"""Shared bounded cold evaluation trials for structural regression benchmarks."""

# ruff: noqa: INP001 - standalone benchmark helper

import dataclasses
import typing
from collections import Counter

from structural_search import instrument

if typing.TYPE_CHECKING:
    from collections.abc import Callable

    from bilt import Implementation


@dataclasses.dataclass
class BoundedSearchTrial[T]:
    """Evaluate one fresh model and check its result outside timing."""

    implementation: Implementation
    evaluate: Callable[[], T]
    verify: Callable[[T], dict[str, object]]
    matching_budget: int
    resolution_budget: int
    result: T | None = None
    counts: Counter[str] = dataclasses.field(default_factory=Counter)
    checked: bool = False

    def analyse(self) -> None:
        """Evaluate the public field with deterministic structural work limits."""
        resources, self.counts = instrument(
            "scc", matching_budget=self.matching_budget, resolution_budget=self.resolution_budget
        )
        with resources, self.implementation:
            self.result = self.evaluate()

    def check(self) -> dict[str, object]:
        """Verify the numerical reference before reporting structural work."""
        if self.result is None:
            msg = "Expected a calculated result."
            raise AssertionError(msg)
        details = self.verify(self.result)
        self.checked = True
        return {
            "status": "solved",
            **details,
            "matching_budget": self.matching_budget,
            "resolution_budget": self.resolution_budget,
            "matching_attempts": self.counts["execution_matching_calls"],
            "resolution_entries": self.counts["dependency_resolution_entries"],
            "planning_rejections": self.counts["planning_rejections"],
        }

    def close(self) -> None:
        """The analysis context owns all trial resources."""
