"""Exercise repeated-target native isolation through realisation and both backends."""

import typing
from unittest.mock import patch

import pytest

from bilt import Implementation, Interface, equation, field, system
from bilt.symbolic._compiler_session import symbolic_compiler_scope
from bilt.symbolic._expressions import Expr
from bilt.symbolic._isolation import _isolate as isolation
from bilt.symbolic._isolation._isolate import isolate
from bilt.symbolic._native_ir import NativeEquationForest, NativeExpressionGraph

if typing.TYPE_CHECKING:
    from bilt._backend import Backend


@system
class AffineChain(metaclass=Interface):
    x: float = field()
    y: float = field()
    a: float = field()
    b: float = field()
    c: float = field()
    d: float = field()


@equation
def balance(x: float, a: float, b: float, c: float, d: float) -> bool:
    return a * x + b == c * x + d


@equation
def link(x: float, y: float, a: float) -> bool:
    return y + a * y == x


def test_repeated_target_realises_native_affine_chain(backend: Backend) -> None:
    model = Implementation(AffineChain, [balance, link])
    with (
        patch.object(
            NativeEquationForest, "isolate_affine", autospec=True, side_effect=NativeEquationForest.isolate_affine
        ) as native,
        patch.object(isolation, "_isolate_affine_reference", side_effect=AssertionError("Python affine isolation")),
    ):
        assert model.evaluate({"a": 3.0, "b": 2.0, "c": 1.0, "d": 10.0}, "y", backend) == pytest.approx(1.0)
        assert {query.args[1] for query in native.call_args_list} >= {"x", "y"}


@equation
def inverse_balance(x: float, a: float, b: float, c: float, d: float) -> bool:
    return a * (x + b) == c + d


@equation
def inverse_link(x: float, y: float, a: float, b: float) -> bool:
    return a * y + b == x


def test_single_target_realises_native_inverse_chain(backend: Backend) -> None:
    model = Implementation(AffineChain, [inverse_balance, inverse_link])
    with (
        patch.object(
            NativeEquationForest, "isolate_inverse", autospec=True, side_effect=NativeEquationForest.isolate_inverse
        ) as native,
        patch.object(
            isolation, "_isolate_single_occurrence_reference", side_effect=AssertionError("Python inverse rules")
        ),
    ):
        assert model.evaluate({"a": 2.0, "b": 1.0, "c": 2.0, "d": 8.0}, "y", backend) == pytest.approx(1.5)
        assert {query.args[1].head.value for query in native.call_args_list} >= {"x", "y"}


def test_scalar_forest_is_shared_between_inverse_and_affine_queries() -> None:
    x, y, a, b, c = (Expr.symbol(name) for name in ("x", "y", "a", "b", "c"))
    tree = a * x + b * x == y + c
    expected_x, expected_y = isolate(tree, x), isolate(tree, y)
    with patch.object(NativeExpressionGraph, "from_trees", wraps=NativeExpressionGraph.from_trees) as importer:
        for _ in range(2):
            with symbolic_compiler_scope():
                assert isolate(tree, x).as_tree() is expected_x.as_tree()
                assert isolate(tree, y).as_tree() is expected_y.as_tree()
                assert isolate(tree, x).as_tree() is expected_x.as_tree()
        expected_imports = 2
        assert importer.call_count == expected_imports


def test_selected_plan_reuses_graph_imported_during_analysis(backend: Backend) -> None:
    model = Implementation(AffineChain, [inverse_balance, inverse_link])
    equations = tuple(source.__bilt_equation_tree__ for source in (inverse_balance, inverse_link))
    with (
        symbolic_compiler_scope() as compiler,
        patch.object(NativeExpressionGraph, "from_trees", wraps=NativeExpressionGraph.from_trees) as importer,
    ):
        assert compiler.classify(equations, ("x", "y")) is not None
        assert model.evaluate({"a": 2.0, "b": 1.0, "c": 2.0, "d": 8.0}, "y", backend) == pytest.approx(1.5)
        importer.assert_called_once()
