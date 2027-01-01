"""The native matcher retains route choices and original Python source identities."""

from unittest.mock import patch

import pytest

from bilt import Implementation, Interface, equation, field, system, transform
from bilt._native import NativePlanningSession
from bilt.core._structural_analysis._causalization_block_solver import _search as search
from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import FullIncidenceGraph
from bilt.core._sub_system import SubSystemConstituent


def test_matching_preserves_child_and_parent_source_identity() -> None:
    @system
    class Child(metaclass=Interface):
        a: float = field()
        b: float = field()
        c: float = field()

    @transform
    def b(a: float) -> float:
        return a * 2

    @transform
    def c(a: float) -> float:
        return a + 1

    child = SubSystemConstituent("child", Implementation(Child, [b, c]))

    @equation
    def supply(source: float, child: Child) -> bool:
        return child.a == source

    incidence = FullIncidenceGraph([child, supply])

    def assignments_for(available: set[str]) -> dict[str, object]:
        planning = NativePlanningSession(incidence.native, list(available))
        session = search.start_local_search(
            incidence, available, None, search.SessionCandidates(planning, preferred=False)
        )
        return dict(next(search.candidate_assignments(incidence, session, {})))

    assignments = assignments_for({"source"})
    assert assignments == {"child.a": supply, "child.b": child, "child.c": child}
    assert assignments_for({"child.a", "child.b"})["child.c"] is child


def test_only_value_lookup_resolves_a_python_source() -> None:
    @transform
    def result(raw: float) -> float:
        return raw

    incidence = FullIncidenceGraph([result])
    planning = NativePlanningSession(incidence.native, ["raw"])
    session = search.start_local_search(
        incidence, {"raw"}, "result", search.SessionCandidates(planning, preferred=False)
    )
    with patch.object(incidence, "constituent", wraps=incidence.constituent) as resolve:
        candidate = next(search.candidate_assignments(incidence, session, {}))
        assert len(candidate) == 1
        assert tuple(candidate) == ("result",)
        assert "result" in candidate
        for name in ("raw", "unknown"):
            assert name not in candidate
            assert candidate.get(name) is None
            with pytest.raises(KeyError) as error:
                _ = candidate[name]
            assert error.value.args == (name,)
        resolve.assert_not_called()
        assert candidate["result"] is result
        resolve.assert_called_once_with(incidence.source_id(result))
