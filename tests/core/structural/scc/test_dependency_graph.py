"""Differential checks for native dependency selection and SCC scheduling."""

import random

import pytest
from dependency_planning_reference import native_dependency_plan, reference_dependency_plan

from bilt._native import plan_dependencies


def test_missing_inputs_follow_original_dependency_stack_order() -> None:
    assert native_dependency_plan({"answer": ("first", "second")}, set(), ("answer",)) == "second"
    assert native_dependency_plan({}, set(), ("unknown",)) == "unknown"
    assert native_dependency_plan({}, {"unknown"}, ("unknown",)) == ()


@pytest.mark.parametrize(
    ("rows", "available", "targets"),
    (([[]], [], [1]), ([None], [1], []), ([[1]], [], [0])),
)
def test_invalid_native_references_are_caller_errors(
    rows: list[list[int] | None], available: list[int], targets: list[int]
) -> None:
    with pytest.raises(ValueError, match="unknown attribute ID"):
        plan_dependencies(rows, available, targets)


def test_native_planning_matches_rustworkx_for_generated_graphs() -> None:
    rng = random.Random(763)  # noqa: S311 - deterministic differential test
    for _ in range(800):
        # Include different row orders, absent producers, supplied boundaries,
        # self-loops, duplicated arcs and multiple (even repeated) targets.
        names = [f"v{number}" for number in range(rng.randrange(1, 32))]
        rng.shuffle(names)
        rows = {name: tuple(rng.choices(names, k=rng.randrange(6))) for name in names if rng.randrange(5)}
        available = set(rng.sample(names, rng.randrange(len(names) + 1)))
        targets = tuple(rng.choices(names, k=rng.randrange(1, 8)))
        assert native_dependency_plan(rows, available, targets) == reference_dependency_plan(rows, available, targets)
