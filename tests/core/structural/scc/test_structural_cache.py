import typing
from contextvars import copy_context

import pytest

from bilt import Implementation, Interface, equation, evaluation_batch, field, system, transform
from bilt._backend._errors import BiltUnsupportedNodeError
from bilt._backend._python._backend import PYTHON_BACKEND
from bilt.core._evaluation_context import EvaluationContext
from bilt.core._evaluation_request import EvaluationRequest
from bilt.core._structural_analysis._causalization_block_solver._backend import CausalizationStructuralAnalyzer
from bilt.core._structural_analysis._causalization_block_solver._errors import (
    BiltExecutionPlanError,
)
from bilt.core._structural_analysis._causalization_block_solver._route_cache import route_cache_scope
from bilt.core._structural_analysis._causalization_block_solver._structural_cache import (
    get_structural_cache,
    structural_cache_scope,
)
from bilt.core._structural_analysis._causalization_block_solver._structural_scope import inspect_structure
from bilt.symbolic._domains import Domain


@system
class Ports(metaclass=Interface):
    a: float = field()
    b: float = field()


@equation
def relation(a: float, b: float) -> bool:
    return b == 2 * a


@transform
def b(a: float) -> float:
    return 2 * a


def test_batch_reuses_child_scopes_across_public_evaluations() -> None:
    @system
    class Parent(metaclass=Interface):
        child: Ports = field()
        first: float = field()
        second: float = field()

    @equation
    def first(first: float, child: Ports) -> bool:
        return first == child.b

    @equation
    def second(second: float, child: Ports) -> bool:
        return second == child.b + 1.0

    def make_parent() -> Implementation:
        child = Implementation(Ports, [relation])
        return Implementation(Parent, [first, second], internal_implementations={"child": child})

    parent = make_parent()
    expected_first, expected_second = 6.0, 9.0
    with evaluation_batch():
        cache = get_structural_cache()
        assert cache is not None
        assert parent.evaluate({"child.a": 3.0}, "first", PYTHON_BACKEND) == expected_first
        first_count = cache.entry_count()
        with evaluation_batch():
            assert get_structural_cache() is cache
            assert parent.evaluate({"child.a": 4.0}, "second", PYTHON_BACKEND) == expected_second
        second_new_scopes = cache.entry_count() - first_count

    assert get_structural_cache() is None
    with evaluation_batch():
        fresh_cache = get_structural_cache()
        assert fresh_cache is not None
        assert make_parent().evaluate({"child.a": 4.0}, "second", PYTHON_BACKEND) == expected_second
        assert 0 < second_new_scopes < fresh_cache.entry_count()


def test_batch_releases_cache_on_error_even_in_copied_context() -> None:
    inherited = copy_context()

    def abort() -> typing.Never:
        nonlocal inherited
        with evaluation_batch():
            inherited = copy_context()
            assert inherited.run(get_structural_cache) is not None
            message = "batch failed"
            raise RuntimeError(message)

    with pytest.raises(RuntimeError, match="batch failed"):
        abort()
    assert get_structural_cache() is None
    assert inherited.run(get_structural_cache) is None


def test_realisation_failure_invalidates_routes_but_preserves_structural_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    analyser = CausalizationStructuralAnalyzer([b], PYTHON_BACKEND)
    request = EvaluationRequest(output="b", input_domains={"a": Domain.scalar()})

    def refuse(*_: object, **__: object) -> typing.Never:
        message = "Compilation refused"
        raise BiltUnsupportedNodeError(message)

    monkeypatch.setattr(PYTHON_BACKEND, "transpile", refuse)
    with structural_cache_scope() as cache, route_cache_scope(), EvaluationContext():
        assert analyser.required_inputs_for_target({"a"}, "b") == frozenset({"a"})
        scope = inspect_structure(analyser.full_incidence_graph, {"a"}, {"b"})
        first_count = cache.entry_count()
        with pytest.raises(BiltExecutionPlanError, match="Compilation refused"):
            analyser.analyse(request)
        assert analyser.required_inputs_for_target({"a"}, "b") is None
        assert inspect_structure(analyser.full_incidence_graph, {"a"}, {"b"}) == scope
        assert cache.entry_count() == first_count
