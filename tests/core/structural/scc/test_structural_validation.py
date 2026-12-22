import typing

import pytest

from bilt import Implementation, Interface, equation, field, system, transform
from bilt.core._structural_analysis._causalization_block_solver._coupling import coupled_ancestors
from bilt.core._structural_analysis._causalization_block_solver._errors import (
    BiltOverconstrainedError,
    BiltUnderconstrainedError,
)
from bilt.core._structural_analysis._causalization_block_solver._expand_structure import StructuralExpansion
from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import FullIncidenceGraph
from bilt.core._structural_analysis._causalization_block_solver._structural_validation import (
    validate_local_structure,
    validate_request_structure,
)
from bilt.core._sub_system import SubSystemConstituent


@system
class Ports(metaclass=Interface):
    a: float = field()
    x: float = field()


@equation
def relation(a: float, x: float) -> bool:
    return x == a + 1


def test_local_validation_translates_native_partition_and_diagnostics() -> None:
    @transform
    def x(a: float) -> float:
        return a + 1

    @equation
    def another(a: float, x: float) -> bool:
        return x == a + 1

    incidence = FullIncidenceGraph([x])
    supplied = frozenset({incidence.attribute_nodes["a"]})
    partition = validate_local_structure(incidence, supplied)
    assert partition.well_determined == {0, incidence.attribute_nodes["x"]}
    with pytest.raises(BiltUnderconstrainedError, match="a, x"):
        validate_local_structure(incidence, frozenset())

    competing = FullIncidenceGraph([x, another])
    with pytest.raises(BiltOverconstrainedError, match="another"):
        validate_local_structure(competing, frozenset({competing.attribute_nodes["a"]}))


def _unexpected_snapshot(*_: object) -> typing.Never:
    pytest.fail("Validation and coupling checks must not decode a full snapshot.")


def test_child_validation_and_acyclic_preflight_leave_the_snapshot_undecoded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(StructuralExpansion, "snapshot", _unexpected_snapshot)
    monkeypatch.setattr(StructuralExpansion, "constraints", _unexpected_snapshot)
    child = SubSystemConstituent("child", Implementation(Ports, [relation]))
    result = validate_request_structure(FullIncidenceGraph([child]), {"child.a"}, "child.x")
    assert result is not None
    assert coupled_ancestors(result, "child.x") == ()


def test_expanded_validation_formats_qualified_diagnostics_without_a_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @equation
    def other(a: float, x: float) -> bool:
        return x == a * 2

    monkeypatch.setattr(StructuralExpansion, "snapshot", _unexpected_snapshot)
    child = SubSystemConstituent("child", Implementation(Ports, [relation]))
    with pytest.raises(BiltUnderconstrainedError) as under:
        validate_request_structure(FullIncidenceGraph([child]), set(), "child.x")
    assert str(under.value) == (
        "Cannot compute child.x from available inputs []. "
        "Underconstrained problem involving attributes: child.a, child.x."
    )

    child = SubSystemConstituent("child", Implementation(Ports, [relation, other]))
    with pytest.raises(BiltOverconstrainedError) as over:
        validate_request_structure(FullIncidenceGraph([child]), {"child.a"}, "child.x")
    assert str(over.value) == (
        "Cannot compute child.x from available inputs ['child.a']. "
        "Overconstrained problem involving constituents: child.other, child.relation. "
        "Reassess the supplied constituents."
    )
