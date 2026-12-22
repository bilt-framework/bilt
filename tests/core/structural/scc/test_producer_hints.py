import typing

import pytest
from producer_hints_reference import reference_producer_hints

from bilt import Interface, equation, field, system
from bilt._native import NativeProducerHints
from bilt.core._structural_analysis._causalization_block_solver._expand_structure import (
    ExpandedConstraint,
    ExpansionSnapshot,
)
from bilt.core._structural_analysis._causalization_block_solver._producer_hints import infer_producers

if typing.TYPE_CHECKING:
    from bilt.core._equation import BasicEquation


def test_forward_producers_recognises_small_local_linear_block() -> None:
    @equation
    def total(a: float, x: float, y: float) -> bool:
        return x + y == a

    @equation
    def difference(b: float, x: float, y: float) -> bool:
        return x - y == b

    constraints = (
        ExpandedConstraint(("inner",), total, frozenset({"inner.a", "inner.x", "inner.y"})),
        ExpandedConstraint(("inner",), difference, frozenset({"inner.b", "inner.x", "inner.y"})),
    )
    snapshot = ExpansionSnapshot(
        constraints=constraints,
        attributes=frozenset({"inner.a", "inner.b", "inner.x", "inner.y"}),
        available=frozenset({"inner.a", "inner.b"}),
        unresolved=(),
        expanded_paths=frozenset({("inner",)}),
        query_count=0,
    )

    producers = infer_producers(snapshot)
    assert set(producers) == {"inner.x", "inner.y"}
    assert set(producers.values()) == set(constraints)


def test_forward_producers_does_not_prefer_nonlinear_coupling() -> None:
    @equation
    def total(a: float, x: float, y: float) -> bool:
        return x * y == a

    @equation
    def difference(b: float, x: float, y: float) -> bool:
        return x - y == b

    constraints = (
        ExpandedConstraint((), total, frozenset({"a", "x", "y"})),
        ExpandedConstraint((), difference, frozenset({"b", "x", "y"})),
    )
    snapshot = ExpansionSnapshot(
        constraints=constraints,
        attributes=frozenset({"a", "b", "x", "y"}),
        available=frozenset({"a", "b"}),
        unresolved=(),
        expanded_paths=frozenset(),
        query_count=0,
    )

    assert infer_producers(snapshot) == {}


@pytest.mark.parametrize("size", (3, 4))
def test_forward_producers_recognises_larger_sparse_linear_blocks(size: int) -> None:
    four_variables = 4

    @equation
    def first(a: float, x: float, y: float) -> bool:
        return x + y == a

    @equation
    def second(b: float, y: float, z: float) -> bool:
        return y + z == b

    @equation
    def third(c: float, x: float, z: float) -> bool:
        return x + z == c

    @equation
    def third_four(c: float, z: float, w: float) -> bool:
        return z + w == c

    @equation
    def fourth(d: float, w: float, x: float) -> bool:
        return w + 2 * x == d

    pairs: list[tuple[BasicEquation, set[str]]] = [
        (first, {"a", "x", "y"}),
        (second, {"b", "y", "z"}),
        (third, {"c", "x", "z"}),
    ]
    if size == four_variables:
        pairs[2] = (third_four, {"c", "z", "w"})
        pairs.append((fourth, {"d", "w", "x"}))
    constraints = tuple(ExpandedConstraint((), source, frozenset(names)) for source, names in pairs)
    known = frozenset({"a", "b", "c", "d"} if size == four_variables else {"a", "b", "c"})
    unknown = {"x", "y", "z", "w"} if size == four_variables else {"x", "y", "z"}
    snapshot = ExpansionSnapshot(
        constraints=constraints,
        attributes=frozenset(known | unknown),
        available=known,
        unresolved=(),
        expanded_paths=frozenset(),
        query_count=0,
    )

    producers = infer_producers(snapshot)
    assert set(producers) == unknown
    assert set(producers.values()) == set(constraints)


def test_forward_producers_recognises_mixed_parent_child_linear_block() -> None:
    @system
    class Child(metaclass=Interface):
        a: float = field()
        x: float = field()
        y: float = field()

    @equation
    def child_relation(a: float, x: float, y: float) -> bool:
        return x + y == a

    @equation
    def parent_link(child: Child, b: float) -> bool:
        return child.x - child.y == b

    constraints = (
        ExpandedConstraint(("child",), child_relation, frozenset({"child.a", "child.x", "child.y"})),
        ExpandedConstraint((), parent_link, frozenset({"child.x", "child.y", "b"})),
    )
    snapshot = ExpansionSnapshot(
        constraints=constraints,
        attributes=frozenset({"child.a", "child.x", "child.y", "b"}),
        available=frozenset({"child.a", "b"}),
        unresolved=(),
        expanded_paths=frozenset({("child",)}),
        query_count=0,
    )
    producers = infer_producers(snapshot)
    assert set(producers) == {"child.x", "child.y"}


def test_forward_producers_does_not_hint_incomplete_coupled_group() -> None:
    @equation
    def first(a: float, x: float, y: float) -> bool:
        return x + y == a

    @equation
    def second(b: float, y: float, z: float) -> bool:
        return y + z == b

    constraints = (
        ExpandedConstraint((), first, frozenset({"a", "x", "y"})),
        ExpandedConstraint((), second, frozenset({"b", "y", "z"})),
    )
    snapshot = ExpansionSnapshot(
        constraints=constraints,
        attributes=frozenset({"a", "b", "x", "y", "z"}),
        available=frozenset({"a", "b"}),
        unresolved=(),
        expanded_paths=frozenset(),
        query_count=0,
    )
    assert infer_producers(snapshot) == {}


def test_partial_matching_hint_boundary_agrees_with_previous_graph() -> None:
    """Check source-ID translation and matching ties against the old graph."""
    for mask in range(512):
        rows = [[attribute for attribute in range(3) if mask & (1 << (3 * row + attribute))] for row in range(3)]
        for attribute_count, selected in ((3, rows), (4, rows), (3, rows[:2])):
            native = NativeProducerHints(attribute_count, selected)
            expected = {tuple(candidate) for candidate in reference_producer_hints(attribute_count, selected)}
            assert {tuple(candidate) for candidate in iter(native.next_candidate, None)} == expected


def test_unsupported_native_hint_does_not_hide_other_supported_component() -> None:
    @equation
    def nonlinear(x: float, y: float) -> bool:
        return x * y == 1

    @equation
    def difference(x: float, y: float) -> bool:
        return x - y == 1

    @equation
    def total(a: float, b: float) -> bool:
        return a + b == 1

    @equation
    def linear(a: float, b: float) -> bool:
        return a - b == 1

    constraints = (
        ExpandedConstraint((), nonlinear, frozenset({"x", "y"})),
        ExpandedConstraint((), difference, frozenset({"x", "y"})),
        ExpandedConstraint((), total, frozenset({"a", "b"})),
        ExpandedConstraint((), linear, frozenset({"a", "b"})),
    )
    snapshot = ExpansionSnapshot(
        constraints=constraints,
        attributes=frozenset({"a", "b", "x", "y"}),
        available=frozenset(),
        unresolved=(),
        expanded_paths=frozenset(),
        query_count=0,
    )
    assert set(infer_producers(snapshot)) == {"a", "b"}
