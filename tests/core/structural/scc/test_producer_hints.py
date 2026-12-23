import pytest
from producer_hints_reference import reference_producer_hints

from bilt import Implementation, Interface, equation, field, system, transform
from bilt._native import NativeProducerHints
from bilt.core._structural_analysis._causalization_block_solver._expand_structure import (
    ExpandedConstraint,
    StructuralExpansion,
)
from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import FullIncidenceGraph
from bilt.core._structural_analysis._causalization_block_solver._producer_hints import _infer_producers
from bilt.core._sub_system import SubSystemConstituent


def _inferred_constraints(expansion: StructuralExpansion) -> dict[str, ExpandedConstraint]:
    expansion.complete()
    forward = expansion._native.forward_producers()  # noqa: SLF001 - inspect source IDs from symbolic inference
    assert forward is not None

    def advance(accepted: list[tuple[str, int]] | None) -> tuple[list[str], list[int]]:
        if accepted is not None:
            forward.accept(accepted)
        return forward.propagate()

    _infer_producers(expansion, advance)
    assignments = forward.assignments()
    rows = expansion.constraints([row for _, row in assignments])
    return {name: constraint for (name, _), constraint in zip(assignments, rows, strict=True)}


def test_forward_producers_recognises_small_local_linear_block() -> None:
    @system
    class Child(metaclass=Interface):
        a: float = field()
        b: float = field()
        x: float = field()
        y: float = field()

    @equation
    def total(a: float, x: float, y: float) -> bool:
        return x + y == a

    @equation
    def difference(b: float, x: float, y: float) -> bool:
        return x - y == b

    child = SubSystemConstituent("inner", Implementation(Child, [total, difference]))
    expansion = StructuralExpansion(FullIncidenceGraph([child]), {"inner.a", "inner.b"}, "inner.x")
    expansion.complete()
    producers = _inferred_constraints(expansion)
    assert set(producers) == {"inner.x", "inner.y"}
    assert {row.operation for row in producers.values()} == {total, difference}
    assert all(row.path == ("inner",) for row in producers.values())


def test_forward_producers_does_not_prefer_nonlinear_coupling() -> None:
    @equation
    def total(a: float, x: float, y: float) -> bool:
        return x * y == a

    @equation
    def difference(b: float, x: float, y: float) -> bool:
        return x - y == b

    expansion = StructuralExpansion(FullIncidenceGraph([total, difference]), {"a", "b"}, "x")
    assert _inferred_constraints(expansion) == {}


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

    operations = [first, second, third]
    known = {"a", "b", "c"}
    unknown = {"x", "y", "z"}
    if size == four_variables:
        operations = [first, second, third_four, fourth]
        known.add("d")
        unknown.add("w")
    expansion = StructuralExpansion(FullIncidenceGraph(operations), known, "x")
    producers = _inferred_constraints(expansion)
    assert set(producers) == unknown
    assert {row.operation for row in producers.values()} == set(operations)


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

    child = SubSystemConstituent("child", Implementation(Child, [child_relation]))
    expansion = StructuralExpansion(FullIncidenceGraph([child, parent_link]), {"child.a", "b"}, "child.x")
    expansion.complete()
    assert set(_inferred_constraints(expansion)) == {"child.x", "child.y"}


def test_forward_producers_does_not_hint_incomplete_coupled_group() -> None:
    @equation
    def first(a: float, x: float, y: float) -> bool:
        return x + y == a

    @equation
    def second(b: float, y: float, z: float) -> bool:
        return y + z == b

    expansion = StructuralExpansion(FullIncidenceGraph([first, second]), {"a", "b"}, "x")
    assert _inferred_constraints(expansion) == {}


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

    @transform
    def result(a: float, x: float) -> float:
        return a + x

    operations = [nonlinear, difference, total, linear, result]
    expansion = StructuralExpansion(FullIncidenceGraph(operations), set(), "result")
    assert set(_inferred_constraints(expansion)) == {"a", "b"}
