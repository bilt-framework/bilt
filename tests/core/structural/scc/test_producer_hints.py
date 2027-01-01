from bilt import Implementation, Interface, equation, field, system, transform
from bilt._native import NativePlanningSession
from bilt.core._structural_analysis._causalization_block_solver._expand_structure import (
    ExpandedConstraint,
    StructuralExpansion,
)
from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import FullIncidenceGraph
from bilt.core._structural_analysis._causalization_block_solver._producer_hints import _infer_producers
from bilt.core._sub_system import SubSystemConstituent


def _accepted_producer_hints(
    incidence: FullIncidenceGraph, available: set[str], target: str
) -> dict[str, ExpandedConstraint]:
    session = NativePlanningSession(incidence.native, list(available))
    expansion = StructuralExpansion(incidence, available, target, session=session)
    expansion.complete()
    assignments: list[tuple[str, int]] = []

    def advance(accepted: list[tuple[str, int]] | None) -> tuple[list[str], list[int]]:
        if accepted is not None:
            assignments.extend(accepted)
        return session.advance_hints(well_determined=False, accepted=accepted)

    _infer_producers(expansion, advance)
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
    producers = _accepted_producer_hints(FullIncidenceGraph([child]), {"inner.a", "inner.b"}, "inner.x")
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

    assert _accepted_producer_hints(FullIncidenceGraph([total, difference]), {"a", "b"}, "x") == {}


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
    producers = _accepted_producer_hints(FullIncidenceGraph([child, parent_link]), {"child.a", "b"}, "child.x")
    assert set(producers) == {"child.x", "child.y"}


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
    producers = _accepted_producer_hints(FullIncidenceGraph(operations), set(), "result")
    assert set(producers) == {"a", "b"}
