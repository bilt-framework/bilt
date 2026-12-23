from bilt import equation, transform
from bilt._backend._python._backend import PYTHON_BACKEND
from bilt.core._evaluation_context import EvaluationContext
from bilt.core._evaluation_request import EvaluationRequest
from bilt.core._structural_analysis._causalization_block_solver import _backend as solver
from bilt.core._structural_analysis._causalization_block_solver import _search as search
from bilt.core._structural_analysis._causalization_block_solver._expand_structure import StructuralExpansion
from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import FullIncidenceGraph
from bilt.core._structural_analysis._causalization_block_solver._matching import build_matching_graph, find_matching
from bilt.core._structural_analysis._causalization_block_solver._producer_hints import infer_producers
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

    incidence = FullIncidenceGraph([relation])
    (selected,) = find_matching(build_matching_graph(incidence, set()))
    target = "x" if selected == "y" else "y"
    session = search.start_local_search(incidence, set(), target)
    assignments = [dict(candidate) for candidate in search.candidate_assignments(incidence, session, {})]
    assert assignments == [{selected: relation}, {target: relation}]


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

    incidence = FullIncidenceGraph([x, x, alternative])
    expansion = StructuralExpansion(incidence, {"a"}, "x")
    forward = infer_producers(expansion)
    assert forward is not None
    session = search.start_local_search(incidence, {"a"}, "x", expansion.matching_preferences(forward))
    failures: dict[PlanStep, RealizationFailure] = {}
    candidates = search.candidate_assignments(incidence, session, failures)
    assert next(candidates)["x"] is x
    failure = PlanStep(operation=x, output="x")
    failures[failure] = RealizationFailure(failed_plan_step=failure)
    assert [dict(candidate) for candidate in candidates] == [{"x": alternative}]
