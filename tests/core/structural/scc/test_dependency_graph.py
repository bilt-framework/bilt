"""Differential checks for native dependency selection and SCC scheduling."""

import random
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from dependency_planning_reference import reference_dependency_plan

from bilt._native import plan_dependencies
from bilt.core._structural_analysis._causalization_block_solver import _dependency_planning as planning
from bilt.core._structural_analysis._causalization_block_solver._dependency_planning import dependency_blocks

if TYPE_CHECKING:
    from collections.abc import Mapping


def _native(
    rows: Mapping[str, tuple[str, ...]], available: set[str], targets: tuple[str, ...]
) -> tuple[tuple[tuple[str, ...], bool], ...] | str:
    return dependency_blocks(dict(zip(rows, rows, strict=True)), available, targets, rows.__getitem__)


def test_diamond_closure_and_lexicographic_order() -> None:
    rows = {"finish": ("c", "b"), "c": ("start",), "b": ("start",), "unreachable": ("missing",)}
    assert _native(rows, {"start"}, ("finish", "finish")) == (
        (("b",), False),
        (("c",), False),
        (("finish",), False),
    )


def test_supplied_values_cut_feedback_and_ignore_candidate_producers() -> None:
    rows = {"a": ("b",), "b": ("a", "missing"), "other": ("other",)}
    assert _native(rows, {"b"}, ("a", "b", "other")) == ((("a",), False), (("other",), True))
    assert _native(rows, {"a", "b"}, ("b", "a")) == ()


def test_missing_inputs_follow_original_dependency_stack_order() -> None:
    assert _native({"answer": ("first", "second")}, set(), ("answer",)) == "second"
    assert _native({}, set(), ("unknown",)) == "unknown"
    assert _native({}, {"unknown"}, ("unknown",)) == ()


def test_disconnected_cycles_and_duplicate_dependency_edges() -> None:
    rows = {"a": ("b", "b"), "b": ("a",), "c": ("c", "b"), "d": ("d",)}
    assert _native(rows, set(), ("d", "c")) == ((("a", "b"), True), (("c",), True), (("d",), True))


def test_native_query_uses_one_bulk_call_and_retains_names_and_objects() -> None:
    # IDs rather than UTF-8 names also preserve unusual Python strings.
    name = "x\ud800"
    step = object()
    with patch.object(planning, "plan_dependencies", wraps=plan_dependencies) as native:
        assert dependency_blocks({name: step}, {"input"}, (name,), lambda _: ("input",)) == (((step,), False),)
        native.assert_called_once()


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
        assert _native(rows, available, targets) == reference_dependency_plan(rows, available, targets)
