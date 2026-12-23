import typing
from contextlib import nullcontext
from contextvars import Context, copy_context

import pytest

from bilt import Implementation, Interface, equation, evaluation_batch, field, system, transform
from bilt._backend._errors import BiltUnsupportedNodeError
from bilt._backend._python._backend import PYTHON_BACKEND
from bilt.core._evaluation_context import EvaluationContext
from bilt.core._evaluation_request import EvaluationRequest
from bilt.core._structural_analysis._causalization_block_solver import _backend as solver
from bilt.core._structural_analysis._causalization_block_solver._backend import CausalizationStructuralAnalyzer
from bilt.core._structural_analysis._causalization_block_solver._errors import BiltExecutionPlanError
from bilt.core._structural_analysis._causalization_block_solver._route_cache import (
    invalidate_route_cache,
    route_cache_scope,
)
from bilt.core._structural_analysis._causalization_block_solver._settle_assignments import (
    child_boundary_probe,
    native_resolution_budget,
)
from bilt.core._sub_system import SubSystemConstituent
from bilt.core._system import _implementation as implementation_module
from bilt.symbolic._domains import Domain

if typing.TYPE_CHECKING:
    import collections.abc

    from bilt._backend import Backend, BackendCase
    from bilt._native import NativeLocalCandidateSearch
    from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import FullIncidenceGraph
    from bilt.core._structural_analysis._causalization_block_solver._search import (
        MatchingPreferences,
        SessionCandidates,
    )
    from bilt.core._structural_analysis._plan import AnalysisPlan
    from bilt.core._structural_analysis._realize import BlockRealizationFailure, BlockRealizationKey, RealizationFailure


@transform
def b(a: float) -> float:
    return 2 * a


@pytest.fixture
def graph_builds(monkeypatch: pytest.MonkeyPatch) -> list[FullIncidenceGraph]:
    original = solver.search.start_local_search
    builds = []

    def build(
        incidence: FullIncidenceGraph,
        available: collections.abc.Set[str],
        output: str | None,
        preferences: MatchingPreferences | SessionCandidates | None = None,
    ) -> NativeLocalCandidateSearch | SessionCandidates | None:
        builds.append(incidence)
        return original(incidence, available, output, preferences)

    monkeypatch.setattr(solver.search, "start_local_search", build)
    return builds


@pytest.mark.parametrize("available", ({"a"}, set()))
def test_reuses_successful_and_unsuccessful_queries(
    available: set[str], graph_builds: list[FullIncidenceGraph]
) -> None:
    analyser = CausalizationStructuralAnalyzer([b], PYTHON_BACKEND)
    expected = frozenset({"a"}) if available else None
    with route_cache_scope():
        assert analyser.required_inputs_for_target(available, "b") == expected
        assert analyser.required_inputs_for_target(available, "b") == expected
    assert len(graph_builds) == 1


def test_keys_distinguish_analyser_and_supplied_inputs(graph_builds: list[FullIncidenceGraph]) -> None:
    dependent = CausalizationStructuralAnalyzer([b], PYTHON_BACKEND)

    @equation
    def constant(b: float) -> bool:
        return b == 1.0

    constant_analyser = CausalizationStructuralAnalyzer([constant], PYTHON_BACKEND)
    available = {"a"}
    with route_cache_scope():
        assert dependent.required_inputs_for_target(available, "b") == frozenset({"a"})
        available.clear()
        assert dependent.required_inputs_for_target(available, "b") is None
        assert constant_analyser.required_inputs_for_target(available, "b") == frozenset()
        assert constant_analyser.required_inputs_for_target(available, "missing") is None
        available.add("a")
        assert dependent.required_inputs_for_target(available, "b") == frozenset({"a"})
    expected_builds = 4
    assert len(graph_builds) == expected_builds


def test_standalone_queries_do_not_retain_cache_between_calls(graph_builds: list[FullIncidenceGraph]) -> None:
    analyser = CausalizationStructuralAnalyzer([b], PYTHON_BACKEND)
    with EvaluationContext():
        for _ in range(2):
            assert analyser.required_inputs_for_target({"a"}, "b") == frozenset({"a"})
    expected_builds = 2
    assert len(graph_builds) == expected_builds


def test_scope_is_discarded_after_exception(graph_builds: list[FullIncidenceGraph]) -> None:
    analyser = CausalizationStructuralAnalyzer([b], PYTHON_BACKEND)

    def abort() -> typing.Never:
        with route_cache_scope():
            analyser.required_inputs_for_target({"a"}, "b")
            message = "abort analysis"
            raise RuntimeError(message)

    with pytest.raises(RuntimeError, match="abort"):
        abort()
    with route_cache_scope():
        assert analyser.required_inputs_for_target({"a"}, "b") == frozenset({"a"})
    expected_builds = 2
    assert len(graph_builds) == expected_builds


@pytest.mark.parametrize(("batch", "expected_queries"), ((False, 2), (True, 1)))
def test_only_an_explicit_batch_shares_queries_across_requests(
    monkeypatch: pytest.MonkeyPatch, graph_builds: list[FullIncidenceGraph], *, batch: bool, expected_queries: int
) -> None:
    child = CausalizationStructuralAnalyzer([b], PYTHON_BACKEND)
    parent = CausalizationStructuralAnalyzer([b], PYTHON_BACKEND)
    original = solver.realize_plan

    def realise(
        plan: AnalysisPlan,
        backend: Backend,
        *,
        block_failures: dict[BlockRealizationKey, BlockRealizationFailure] | None = None,
        allow_nonlinear: bool = False,
    ) -> BackendCase | RealizationFailure | BlockRealizationFailure:
        assert child.required_inputs_for_target({"a"}, "b") == frozenset({"a"})
        assert child.required_inputs_for_target({"a"}, "b") == frozenset({"a"})
        return original(plan, backend, block_failures=block_failures, allow_nonlinear=allow_nonlinear)

    monkeypatch.setattr(solver, "realize_plan", realise)
    request = EvaluationRequest(output="b", input_domains={"a": Domain.scalar()})
    with EvaluationContext(), evaluation_batch() if batch else nullcontext():
        for _ in range(2):
            case = parent.analyse(request)
            expected = 6.0
            assert PYTHON_BACKEND.chain_case(case).callable(a=3.0) == expected
    assert graph_builds.count(child.full_incidence_graph) == expected_queries
    assert child.required_inputs_for_target({"a"}, "b") == frozenset({"a"})
    assert graph_builds.count(child.full_incidence_graph) == expected_queries + 1


def test_batch_cache_distinguishes_probe_and_resolution_budget(graph_builds: list[FullIncidenceGraph]) -> None:
    analyser = CausalizationStructuralAnalyzer([b], PYTHON_BACKEND)
    with evaluation_batch():
        assert analyser.required_inputs_for_target({"a"}, "b") == frozenset({"a"})
        with child_boundary_probe():
            assert analyser.required_inputs_for_target({"a"}, "b") == frozenset({"a"})
            assert analyser.required_inputs_for_target({"a"}, "b") == frozenset({"a"})
        with native_resolution_budget(0), pytest.raises(TypeError, match="resolution-entry budget"):
            analyser.required_inputs_for_target({"a"}, "b")
        assert analyser.required_inputs_for_target({"a"}, "b") == frozenset({"a"})
    expected_builds = 3
    assert len(graph_builds) == expected_builds


def test_invalidation_expires_answers_from_in_progress_queries(
    monkeypatch: pytest.MonkeyPatch, graph_builds: list[FullIncidenceGraph]
) -> None:
    analyser = CausalizationStructuralAnalyzer([b], PYTHON_BACKEND)
    original = analyser._required_inputs_for_target  # noqa: SLF001

    def invalidate_and_query(available: set[str], output: str) -> frozenset[str] | None:
        invalidate_route_cache()
        return original(available, output)

    with evaluation_batch():
        with monkeypatch.context() as patch:
            patch.setattr(analyser, "_required_inputs_for_target", invalidate_and_query)
            assert analyser.required_inputs_for_target({"a"}, "b") == frozenset({"a"})
        assert analyser.required_inputs_for_target({"a"}, "b") == frozenset({"a"})
    expected_builds = 2
    assert len(graph_builds) == expected_builds


def _refuse(*_: object, **__: object) -> typing.Never:
    message = "Compilation refused for cache invalidation test."
    raise BiltUnsupportedNodeError(message)


def test_realisation_failure_invalidates_positive_and_negative_answers(
    monkeypatch: pytest.MonkeyPatch, graph_builds: list[FullIncidenceGraph]
) -> None:
    analyser = CausalizationStructuralAnalyzer([b], PYTHON_BACKEND)
    request = EvaluationRequest(output="b", input_domains={"a": Domain.scalar()})
    monkeypatch.setattr(PYTHON_BACKEND, "transpile", _refuse)
    with evaluation_batch(), EvaluationContext():
        assert analyser.required_inputs_for_target({"a"}, "b") == frozenset({"a"})
        assert analyser.required_inputs_for_target(set(), "b") is None
        with pytest.raises(BiltExecutionPlanError, match="Compilation refused"):
            analyser.analyse(request)
        before = len(graph_builds)
        for _ in range(2):
            assert analyser.required_inputs_for_target({"a"}, "b") is None
            assert analyser.required_inputs_for_target(set(), "b") is None
        expected_builds = 2
        assert len(graph_builds) - before == expected_builds


@pytest.mark.parametrize("separate_context", (False, True))
def test_child_failure_invalidates_cached_parent_route(
    monkeypatch: pytest.MonkeyPatch, *, separate_context: bool
) -> None:
    @system
    class Ports(metaclass=Interface):
        a: float = field()
        b: float = field()

    monkeypatch.setattr(implementation_module, "CausalizationStructuralAnalyzer", CausalizationStructuralAnalyzer)
    implementation = Implementation(Ports, [b])
    child = SubSystemConstituent("child", implementation)
    parent = CausalizationStructuralAnalyzer([child], PYTHON_BACKEND)
    request = EvaluationRequest(output="b", input_domains={"a": Domain.scalar()})
    monkeypatch.setattr(PYTHON_BACKEND, "transpile", _refuse)
    with evaluation_batch(), EvaluationContext():
        assert parent.required_inputs_for_target({"child.a"}, "child.b") == frozenset({"child.a"})
        child_analyser = implementation.analyser_for(PYTHON_BACKEND)
        context = Context() if separate_context else copy_context()
        with pytest.raises(BiltExecutionPlanError):
            context.run(child_analyser.analyse, request)
        assert parent.required_inputs_for_target({"child.a"}, "child.b") is None
