from bilt import equation, transform
from bilt._backend._python._backend import PYTHON_BACKEND
from bilt.core._evaluation_context import EvaluationContext
from bilt.core._evaluation_request import EvaluationRequest
from bilt.core._structural_analysis._causalization_block_solver import _backend as solver
from bilt.core._structural_analysis._causalization_block_solver import _search as search
from bilt.core._structural_analysis._causalization_block_solver._matching import MatchingGraph, find_matching
from bilt.core._structural_analysis._plan import PlanStep
from bilt.core._structural_analysis._realize import RealizationFailure
from bilt.symbolic._domains import Domain


@transform
def x(a: float) -> float:
    return a + 1


@transform
def y(a: float) -> float:
    return a * 2


def test_matching_omitting_target_still_explores_alternatives() -> None:
    @equation
    def relation(x: float, y: float) -> bool:
        return x == y + 1

    graph = MatchingGraph.from_table(["x", "y", relation], [(0, 2, 0), (1, 2, 1)])
    assert find_matching(graph) == {"y": relation}
    assignments = list(search.candidate_assignments(graph, {}, output="x"))
    assert any(assignment.get("x") is relation for assignment in assignments)


def test_supplied_target_needs_no_producer() -> None:
    analyser = solver.CausalizationStructuralAnalyzer([y], PYTHON_BACKEND)
    assert analyser.required_inputs_for_target({"x"}, "x") == frozenset({"x"})
    with EvaluationContext():
        case = analyser.analyse(EvaluationRequest(output="x", input_domains={"x": Domain.scalar()}))
        expected = 4.0
        assert PYTHON_BACKEND.chain_case(case).callable(x=expected) == expected


def test_failed_preferred_producer_keeps_other_route_available() -> None:
    @equation
    def alternative(x: float, a: float) -> bool:
        return x == a * 2

    graph = MatchingGraph.from_table(["x", x, alternative], [(0, 1, 1), (0, 2, 1)])

    failures: dict[PlanStep, RealizationFailure] = {}
    candidates = search.candidate_assignments(graph, failures, output="x")
    first = next(candidates)
    failures[PlanStep(operation=first["x"], output="x")] = RealizationFailure(
        failed_plan_step=PlanStep(operation=first["x"], output="x")
    )
    assert any(candidate.get("x") is not first["x"] for candidate in candidates)
