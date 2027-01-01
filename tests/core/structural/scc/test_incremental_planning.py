"""Ordinary property requests can reuse a compatible previous structural matching."""

import typing

import pytest

from bilt import transform
from bilt._backend._python._backend import PYTHON_BACKEND
from bilt._native import NativeLocalMatching
from bilt.core._evaluation_context import EvaluationContext
from bilt.core._evaluation_request import EvaluationRequest
from bilt.core._structural_analysis._causalization_block_solver import _backend as solver
from bilt.core._structural_analysis._causalization_block_solver._backend import CausalizationStructuralAnalyzer
from bilt.core._structural_analysis._plan import PlanStep
from bilt.core._structural_analysis._realize import RealizationFailure
from bilt.symbolic._domains import Domain

if typing.TYPE_CHECKING:
    import collections.abc

    from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import FullIncidenceGraph
    from bilt.core._structural_analysis._causalization_block_solver._search import (
        SessionCandidates,
    )


@transform
def base(a: float) -> float:
    return a + 1


@transform
def left(base: float) -> float:
    return base * 2


@transform
def right(base: float) -> float:
    return base * 3


def _evaluate(analyser: CausalizationStructuralAnalyzer, output: str, inputs: dict[str, float]) -> float:
    request = EvaluationRequest(output=output, input_domains=dict.fromkeys(inputs, Domain.scalar()))
    with EvaluationContext():
        plan = analyser.analyse(request)
        compiled = PYTHON_BACKEND.chain_case(plan)
        used = {name: value for name, value in inputs.items() if name in compiled.parameters}
        return typing.cast("float", compiled.callable(**used))


@pytest.mark.parametrize(("reject_seed", "expected_builds"), ((False, 1), (True, 2)))
def test_second_output_reuses_only_a_valid_prior_matching(
    monkeypatch: pytest.MonkeyPatch, expected_builds: int, *, reject_seed: bool
) -> None:
    analyser = CausalizationStructuralAnalyzer([base, left, right], PYTHON_BACKEND)
    original = solver.search.start_local_search
    builds: list[object] = []

    def counted(
        incidence: FullIncidenceGraph,
        available: collections.abc.Set[str],
        output: str | None,
        preferences: SessionCandidates,
    ) -> SessionCandidates | None:
        builds.append((incidence, frozenset(available)))
        return original(incidence, available, output, preferences)

    monkeypatch.setattr(solver.search, "start_local_search", counted)

    assert _evaluate(analyser, "left", {"a": 3.0}) == pytest.approx(8.0)
    if reject_seed:
        step = PlanStep(operation=left, output="left")
        analyser._failures[step] = RealizationFailure(failed_plan_step=step)  # noqa: SLF001
    assert _evaluate(analyser, "right", {"a": 3.0}) == pytest.approx(12.0)
    assert len(builds) == expected_builds


def test_seed_failure_falls_back_to_current_target_search(monkeypatch: pytest.MonkeyPatch) -> None:
    analyser = CausalizationStructuralAnalyzer([base, left, right], PYTHON_BACKEND)
    original = solver.search.start_local_search
    builds: list[object] = []

    def counted(
        incidence: FullIncidenceGraph,
        available: collections.abc.Set[str],
        output: str | None,
        preferences: SessionCandidates,
    ) -> SessionCandidates | None:
        builds.append((incidence, frozenset(available)))
        return original(incidence, available, output, preferences)

    monkeypatch.setattr(solver.search, "start_local_search", counted)
    assert _evaluate(analyser, "left", {"a": 3.0}) == pytest.approx(8.0)

    # Simulate a successful previous route lacking a producer for the next output.
    # Normal matching search must recover rather than trusting that seed.
    signature = frozenset({("a", Domain.scalar())})
    incidence = analyser.full_incidence_graph
    seed = [
        (incidence.planning_ids[operation.__bilt_name__], incidence.source_id(operation)) for operation in (base, left)
    ]
    matching = NativeLocalMatching([(rank, source) for rank, source in seed if source is not None])
    analyser._last_matching = (signature, matching)  # noqa: SLF001
    assert _evaluate(analyser, "right", {"a": 3.0}) == pytest.approx(12.0)
    expected_builds = 2
    assert len(builds) == expected_builds


def test_changed_supplied_boundary_does_not_reuse_matching(monkeypatch: pytest.MonkeyPatch) -> None:
    analyser = CausalizationStructuralAnalyzer([base, left, right], PYTHON_BACKEND)
    original = solver.search.start_local_search
    builds: list[object] = []

    def counted(
        incidence: FullIncidenceGraph,
        available: collections.abc.Set[str],
        output: str | None,
        preferences: SessionCandidates,
    ) -> SessionCandidates | None:
        builds.append((incidence, frozenset(available)))
        return original(incidence, available, output, preferences)

    monkeypatch.setattr(solver.search, "start_local_search", counted)

    assert _evaluate(analyser, "left", {"a": 3.0}) == pytest.approx(8.0)
    assert _evaluate(analyser, "right", {"a": 3.0, "unused": 9.0}) == pytest.approx(12.0)
    expected_builds = 2
    assert len(builds) == expected_builds
