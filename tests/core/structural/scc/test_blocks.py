import pytest

from bilt import equation, transform
from bilt._backend._python._backend import PYTHON_BACKEND
from bilt._native import NativePlanningSession
from bilt.core._structural_analysis._causalization_block_solver._errors import BiltExecutionPlanError
from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import FullIncidenceGraph
from bilt.core._structural_analysis._causalization_block_solver._planning import plan_blocks_many
from bilt.core._structural_analysis._causalization_block_solver._search import (
    SessionCandidates,
    candidate_assignments,
    start_local_search,
)


@transform
def b(a: float) -> float:
    return a * 2


@transform
def c(b: float) -> float:
    return b + 1


@transform
def d(b: float) -> float:
    return b + 2


def test_local_matching_flows_to_ordered_blocks() -> None:
    available = {"a"}
    incidence = FullIncidenceGraph([d, c, b])
    planning = NativePlanningSession(incidence.native, ["a"])
    session = start_local_search(incidence, available, None, SessionCandidates(planning, preferred=False))
    candidate = next(candidate_assignments(incidence, session, {}))
    blocks = plan_blocks_many(candidate, available, ("d", "c"), backend=PYTHON_BACKEND)
    assert tuple(block.steps[0].operation for block in blocks) == (b, c, d)


def test_missing_route_diagnostics_remain_specific_to_the_caller() -> None:
    incidence = FullIncidenceGraph([c])
    planning = NativePlanningSession(incidence.native, [])
    session = start_local_search(incidence, set(), "c", SessionCandidates(planning, preferred=False))
    candidate = next(candidate_assignments(incidence, session, {}))
    with pytest.raises(BiltExecutionPlanError, match="No supported joint execution route for 'b'"):
        plan_blocks_many(candidate, set(), ("c",), backend=PYTHON_BACKEND)


def test_planning_a_retained_candidate_uses_its_original_source() -> None:
    @equation
    def alternative(b: float, c: float) -> bool:
        return c == 2 * b

    available = {"b"}
    incidence = FullIncidenceGraph([c, alternative])
    planning = NativePlanningSession(incidence.native, ["b"])
    search = start_local_search(incidence, available, "c", SessionCandidates(planning, preferred=False))
    candidates = candidate_assignments(incidence, search, {})
    first = next(candidates)
    second = next(candidates)
    assert first["c"] is not second["c"]

    blocks = plan_blocks_many(first, available, ("c",), backend=PYTHON_BACKEND)
    assert blocks[0].steps[0].operation is first["c"]
