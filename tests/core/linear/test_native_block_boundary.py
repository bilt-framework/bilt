import typing
from functools import partial
from unittest.mock import patch

import pytest

from bilt import Implementation, Interface, Tensor, axis, equation, field, system, transform
from bilt.core._structural_analysis import _realize_block as realization
from bilt.core._structural_analysis._block_classification import classify_coupled_block
from bilt.core._structural_analysis._linear_block import (
    BiltLinearBlockError,
    LinearBlock,
    extract_linear_block,
    extract_qualified_linear_block,
)
from bilt.core._structural_analysis._linear_operator import LinearOperatorBlock
from bilt.core._structural_analysis._nonlinear_block import ResidualBlock
from bilt.core._structural_analysis._plan import PlanBlock, PlanStep
from bilt.core._structural_analysis._qualified_block import QualifiedBlock, QualifiedEquation
from bilt.symbolic._algebra import _affine
from bilt.symbolic._algebra._affine import AffineAnalysisError
from bilt.symbolic._native_ir import NativeExpressionGraph

if typing.TYPE_CHECKING:
    from bilt._backend import Backend


@equation
def balance(x: float, y: float, p: float, a: float) -> bool:
    return a**2 * x + y == p


@equation
def feedback(x: float, y: float, q: float) -> bool:
    return x - y == q


@equation
def product(x: float, y: float, p: float) -> bool:
    return x * y == p


def test_local_block_imports_once_and_retains_the_same_form() -> None:
    block = PlanBlock((PlanStep(feedback, "y"), PlanStep(balance, "x")), is_cyclic=True)
    with patch.object(NativeExpressionGraph, "from_trees", wraps=NativeExpressionGraph.from_trees) as importer:
        expected = extract_linear_block(block)
        importer.assert_not_called()
        with patch.object(_affine, "_depends_on", side_effect=AssertionError("Duplicate Python dependency walk")):
            actual = extract_linear_block(block, native_dependencies=True)
        importer.assert_called_once()
    assert actual == expected
    assert actual.block is block
    assert actual.unknowns == ("x", "y")
    assert actual.row_steps == tuple(reversed(block.steps))
    assert actual.inputs == frozenset({"p", "a", "q"})


def test_qualified_block_preserves_source_paths_and_explicit_order() -> None:
    rows = (QualifiedEquation(feedback, ("inner",)), QualifiedEquation(balance, ("inner",)))
    block = QualifiedBlock(rows, ("inner.y", "inner.x"))
    expected = extract_qualified_linear_block(block)
    actual = extract_qualified_linear_block(block, native_dependencies=True)

    assert actual == expected
    assert actual.block is block
    assert actual.unknowns == block.unknowns
    assert block.rows == rows
    assert block.rows[0].source is feedback
    assert block.rows[1].path == ("inner",)


def test_repeated_source_in_different_instances_is_not_deduplicated() -> None:
    rows = (QualifiedEquation(feedback, ("right",)), QualifiedEquation(feedback, ("left",)))
    block = QualifiedBlock(rows, ("right.x", "left.x"))
    actual = extract_qualified_linear_block(block, native_dependencies=True)
    assert actual == extract_qualified_linear_block(block)
    assert actual.block is block
    assert actual.unknowns == ("right.x", "left.x")


def test_native_affine_rejection_retains_original_diagnostic_and_cause() -> None:
    block = PlanBlock((PlanStep(product, "x"), PlanStep(feedback, "y")), is_cyclic=True)
    with pytest.raises(BiltLinearBlockError) as python:
        extract_linear_block(block)
    with pytest.raises(BiltLinearBlockError) as native:
        extract_linear_block(block, native_dependencies=True)
    assert str(native.value) == str(python.value)
    assert isinstance(native.value.__cause__, AffineAnalysisError)
    assert str(native.value.__cause__) == str(python.value.__cause__)

    # A mathematical interpretation rejected by affine analysis must still
    # reach the existing residual-block classification, not fail as an FFI error.
    expected = classify_coupled_block(block, allow_nonlinear=True)
    actual = classify_coupled_block(block, allow_nonlinear=True, native_dependencies=True)
    assert isinstance(actual, ResidualBlock)
    assert actual == expected


def test_invalid_later_row_does_not_mask_earlier_affine_rejection() -> None:
    @transform
    def y(q: float) -> float:
        return q

    block = PlanBlock((PlanStep(product, "x"), PlanStep(y, "y")), is_cyclic=True)
    for native_dependencies in (False, True):
        with pytest.raises(BiltLinearBlockError, match="supported affine form") as raised:
            extract_linear_block(block, native_dependencies=native_dependencies)
        assert isinstance(raised.value.__cause__, AffineAnalysisError)


AXIS = axis("native_block_axis")


def test_tensor_operator_fallback_is_unchanged() -> None:
    @equation
    def total(x: Tensor, y: float) -> bool:
        return x.sum(AXIS) == y

    @equation
    def link(x: Tensor, y: float, p: Tensor) -> bool:
        return x + y == p

    block = PlanBlock((PlanStep(total, "x"), PlanStep(link, "y")), is_cyclic=True)
    expected = classify_coupled_block(block)
    actual = classify_coupled_block(block, native_dependencies=True)
    assert isinstance(actual, LinearOperatorBlock)
    assert actual == expected


@system
class Pair(metaclass=Interface):
    x: float = field()
    y: float = field()
    p: float = field()
    a: float = field()


@system
class Parent(metaclass=Interface):
    q: float = field()


@equation
def coupled(inner: Pair, q: float) -> bool:
    return inner.x - inner.y == q


def test_native_path_realizes_cross_boundary_model(backend: Backend, monkeypatch: pytest.MonkeyPatch) -> None:
    implementation = Implementation(
        Parent, [coupled], internal_implementations={"inner": Implementation(Pair, [balance])}
    )
    monkeypatch.setattr(
        realization, "classify_coupled_block", partial(classify_coupled_block, native_dependencies=True)
    )
    with patch.object(NativeExpressionGraph, "from_trees", wraps=NativeExpressionGraph.from_trees) as importer:
        result = implementation.evaluate({"inner.p": 10.0, "inner.a": 2.0, "q": 5.0}, "inner.x", backend)
        assert importer.called
    assert result == pytest.approx(3.0)


def test_native_snapshot_is_request_local_and_uses_the_current_unknowns() -> None:
    first = PlanBlock((PlanStep(product, "x"),))
    second = PlanBlock((PlanStep(product, "x"), PlanStep(feedback, "y")), is_cyclic=True)
    for _ in range(2):
        form = classify_coupled_block(first, native_dependencies=True)
        assert isinstance(form, LinearBlock)
        with pytest.raises(BiltLinearBlockError):
            classify_coupled_block(second, native_dependencies=True)


def test_native_compiler_error_is_not_reclassified_as_nonlinearity() -> None:
    block = PlanBlock((PlanStep(balance, "x"), PlanStep(feedback, "y")), is_cyclic=True)
    with (
        patch.object(NativeExpressionGraph, "from_trees", side_effect=RuntimeError("native compiler error")),
        pytest.raises(RuntimeError, match="native compiler error"),
    ):
        classify_coupled_block(block, allow_nonlinear=True, native_dependencies=True)
