import typing
from unittest.mock import patch

import pytest

from bilt import Implementation, Interface, Tensor, axis, equation, field, system, transform
from bilt.core._structural_analysis import _linear_block, _linear_operator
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
from bilt.symbolic import _compiler_session
from bilt.symbolic._algebra._affine import AffineAnalysisError
from bilt.symbolic._compiler_session import (
    SymbolicCompilerSession,
    current_symbolic_compiler,
    symbolic_compiler_scope,
)
from bilt.symbolic._expressions import Expr
from bilt.symbolic._isolation._isolate import isolate
from bilt.symbolic._native_ir import NativeEquationForest, NativeExpressionGraph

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
        with symbolic_compiler_scope(native_affine=False):
            expected = extract_linear_block(block)
        importer.assert_not_called()
        with (
            symbolic_compiler_scope(),
            patch.object(_linear_block, "as_affine", side_effect=AssertionError("Python affine extraction")),
        ):
            actual = extract_linear_block(block)
        importer.assert_called_once()
    assert actual == expected
    assert actual.block is block
    assert actual.unknowns == ("x", "y")
    assert actual.row_steps == tuple(reversed(block.steps))
    assert actual.inputs == frozenset({"p", "a", "q"})


def test_qualified_block_preserves_source_paths_and_explicit_order() -> None:
    rows = (QualifiedEquation(feedback, ("inner",)), QualifiedEquation(balance, ("inner",)))
    block = QualifiedBlock(rows, ("inner.y", "inner.x"))
    with symbolic_compiler_scope(native_affine=False):
        expected = extract_qualified_linear_block(block)
    with symbolic_compiler_scope():
        actual = extract_qualified_linear_block(block)

    assert actual == expected
    assert actual.block is block
    assert actual.unknowns == block.unknowns
    assert block.rows == rows
    assert block.rows[0].source is feedback
    assert block.rows[1].path == ("inner",)


def test_repeated_source_in_different_instances_is_not_deduplicated() -> None:
    rows = (QualifiedEquation(feedback, ("right",)), QualifiedEquation(feedback, ("left",)))
    block = QualifiedBlock(rows, ("right.x", "left.x"))
    with symbolic_compiler_scope(native_affine=True):
        actual = extract_qualified_linear_block(block)
    with symbolic_compiler_scope(native_affine=False):
        assert actual == extract_qualified_linear_block(block)
    assert actual.block is block
    assert actual.unknowns == ("right.x", "left.x")


def test_native_affine_rejection_retains_original_diagnostic_and_cause() -> None:
    block = PlanBlock((PlanStep(product, "x"), PlanStep(feedback, "y")), is_cyclic=True)
    with symbolic_compiler_scope(native_affine=False), pytest.raises(BiltLinearBlockError) as python:
        extract_linear_block(block)
    with (
        patch.object(_linear_block, "as_affine", side_effect=AssertionError("Python affine extraction")),
        pytest.raises(BiltLinearBlockError) as native,
    ):
        extract_linear_block(block)
    assert str(native.value) == str(python.value)
    assert isinstance(native.value.__cause__, AffineAnalysisError)
    assert str(native.value.__cause__) == str(python.value.__cause__)

    # A mathematical interpretation rejected by affine analysis must still
    # reach the existing residual-block classification, not fail as an FFI error.
    with symbolic_compiler_scope(native_affine=False):
        expected = classify_coupled_block(block, allow_nonlinear=True)
    with symbolic_compiler_scope(native_affine=True):
        actual = classify_coupled_block(block, allow_nonlinear=True)
    assert isinstance(actual, ResidualBlock)
    assert actual == expected


def test_invalid_later_row_does_not_mask_earlier_affine_rejection() -> None:
    @transform
    def y(q: float) -> float:
        return q

    block = PlanBlock((PlanStep(product, "x"), PlanStep(y, "y")), is_cyclic=True)
    with (
        patch.object(_linear_block, "as_affine", side_effect=AssertionError("Python affine extraction")),
        pytest.raises(BiltLinearBlockError, match="supported affine form") as raised,
    ):
        extract_linear_block(block)
    assert isinstance(raised.value.__cause__, AffineAnalysisError)


AXIS = axis("native_block_axis")


def test_native_tensor_operator_classification_does_not_replay_python() -> None:
    @equation
    def total(x: Tensor, y: float) -> bool:
        return x.sum(AXIS) == y

    @equation
    def link(x: Tensor, y: float, p: Tensor) -> bool:
        return x + y == p

    block = PlanBlock((PlanStep(total, "x"), PlanStep(link, "y")), is_cyclic=True)
    with symbolic_compiler_scope(native_affine=False):
        expected = classify_coupled_block(block)
    with (
        symbolic_compiler_scope(native_affine=True),
        patch.object(_linear_block, "as_affine", side_effect=AssertionError("Python affine extraction")),
        patch.object(
            _linear_operator, "_validate_operator_rows", side_effect=AssertionError("Separate tensor validation")
        ),
    ):
        actual = classify_coupled_block(block)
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


def test_native_path_realizes_cross_boundary_model(backend: Backend) -> None:
    implementation = Implementation(
        Parent, [coupled], internal_implementations={"inner": Implementation(Pair, [balance])}
    )
    with (
        symbolic_compiler_scope(native_affine=True),
        patch.object(NativeExpressionGraph, "from_trees", wraps=NativeExpressionGraph.from_trees) as importer,
        patch.object(
            SymbolicCompilerSession, "classify", autospec=True, side_effect=SymbolicCompilerSession.classify
        ) as queries,
    ):
        result = implementation.evaluate({"inner.p": 10.0, "inner.a": 2.0, "q": 5.0}, "inner.x", backend)
        assert importer.called
        assert queries.call_count > importer.call_count
    assert result == pytest.approx(3.0)


def test_native_snapshot_is_request_local_and_uses_the_current_unknowns() -> None:
    first = PlanBlock((PlanStep(product, "x"),))
    second = PlanBlock((PlanStep(product, "x"), PlanStep(feedback, "y")), is_cyclic=True)
    for _ in range(2):
        with symbolic_compiler_scope(native_affine=True):
            form = classify_coupled_block(first)
            assert isinstance(form, LinearBlock)
            with pytest.raises(BiltLinearBlockError):
                classify_coupled_block(second)


def test_native_compiler_error_is_not_reclassified_as_nonlinearity() -> None:
    block = PlanBlock((PlanStep(balance, "x"), PlanStep(feedback, "y")), is_cyclic=True)
    with (
        symbolic_compiler_scope(native_affine=True),
        patch.object(NativeExpressionGraph, "from_trees", side_effect=RuntimeError("native compiler error")),
        pytest.raises(RuntimeError, match="native compiler error"),
    ):
        classify_coupled_block(block, allow_nonlinear=True)


def test_native_forest_reuses_results_across_row_order_and_recompiles_columns() -> None:
    rows = (QualifiedEquation(feedback, ("inner",)), QualifiedEquation(balance, ("inner",)))
    first = QualifiedBlock(rows, ("inner.y", "inner.x"))
    reordered = QualifiedBlock(tuple(reversed(rows)), first.unknowns)
    changed_columns = QualifiedBlock(rows, ("inner.x", "inner.p"))
    with symbolic_compiler_scope(native_affine=False):
        expected = tuple(extract_qualified_linear_block(block) for block in (first, reordered, changed_columns))

    with (
        symbolic_compiler_scope(native_affine=True),
        patch.object(NativeExpressionGraph, "from_trees", wraps=NativeExpressionGraph.from_trees) as importer,
        patch.object(
            NativeEquationForest, "classify", autospec=True, side_effect=NativeEquationForest.classify
        ) as extract,
    ):
        actual = tuple(extract_qualified_linear_block(block) for block in (first, reordered, changed_columns))
        importer.assert_called_once()
        expected_queries = 2
        assert extract.call_count == expected_queries
        assert extract_qualified_linear_block(first) == expected[0]
        assert extract.call_count == expected_queries
    assert actual == expected
    for formulation, block in zip(actual, (first, reordered, changed_columns), strict=True):
        assert formulation.block is block


def test_repeated_equal_trees_keep_distinct_source_rows() -> None:
    @equation
    def same_feedback(x: float, y: float, q: float) -> bool:
        return x - y == q

    rows = (QualifiedEquation(feedback), QualifiedEquation(same_feedback))
    assert rows[0].tree is rows[1].tree
    block = QualifiedBlock(rows, ("x", "y"))
    with symbolic_compiler_scope(native_affine=False):
        expected = extract_qualified_linear_block(block)
    with symbolic_compiler_scope():
        actual = extract_qualified_linear_block(block)
    assert actual == expected
    assert actual.block is block
    assert actual.block.rows[0].source is feedback
    assert actual.block.rows[1].source is same_feedback
    assert len(actual.coefficients) == len(rows)


def test_compiler_scope_is_nested_and_released_on_error() -> None:
    assert current_symbolic_compiler() is None
    with symbolic_compiler_scope(native_affine=True) as outer, symbolic_compiler_scope() as inner:
        assert inner is outer
        assert current_symbolic_compiler() is outer
        with pytest.raises(ValueError, match="Cannot change"), symbolic_compiler_scope(native_affine=False):
            pytest.fail("Nested strategy was changed")
    assert current_symbolic_compiler() is None

    def fail() -> None:
        with symbolic_compiler_scope(native_affine=True) as fresh:
            assert fresh is not outer
            message = "analysis failed"
            raise RuntimeError(message)

    with pytest.raises(RuntimeError, match="analysis failed"):
        fail()
    assert current_symbolic_compiler() is None


def test_new_requests_do_not_reuse_imported_graphs() -> None:
    block = PlanBlock((PlanStep(feedback, "y"), PlanStep(balance, "x")), is_cyclic=True)
    with patch.object(NativeExpressionGraph, "from_trees", wraps=NativeExpressionGraph.from_trees) as importer:
        for _ in range(2):
            with symbolic_compiler_scope(native_affine=True):
                first = extract_linear_block(block)
                assert extract_linear_block(block) == first
        expected_imports = 2
        assert importer.call_count == expected_imports


def test_forest_retention_is_bounded_and_eviction_preserves_results() -> None:
    first, second, third = ((equation.__bilt_equation_tree__,) for equation in (balance, feedback, product))
    with (
        patch.object(_compiler_session, "_MAX_FORESTS", 2),
        patch.object(NativeExpressionGraph, "from_trees", wraps=NativeExpressionGraph.from_trees) as importer,
        symbolic_compiler_scope(native_affine=True) as session,
    ):
        a = session.extract_affine(first, ("x",))
        b = session.extract_affine(second, ("x",))
        assert a is not None
        assert b is not None
        assert session.extract_affine(first, ("x",)) == a
        assert session.extract_affine(third, ("x",)) is not None
        # First was recently used, second was evicted.
        assert session.extract_affine(first, ("x",)) == a
        assert session.extract_affine(second, ("x",)) == b
        expected_imports = 4
        assert importer.call_count == expected_imports


def test_form_retention_is_bounded_independently_of_graphs() -> None:
    rows = (balance.__bilt_equation_tree__,)
    with (
        patch.object(_compiler_session, "_MAX_CLASSIFICATIONS_PER_FOREST", 1),
        patch.object(NativeExpressionGraph, "from_trees", wraps=NativeExpressionGraph.from_trees) as importer,
        patch.object(
            NativeEquationForest, "classify", autospec=True, side_effect=NativeEquationForest.classify
        ) as extract,
        symbolic_compiler_scope(native_affine=True) as session,
    ):
        x = session.extract_affine(rows, ("x",))
        assert x is not None
        assert session.extract_affine(rows, ("y",)) is not None
        assert session.extract_affine(rows, ("x",)) == x
        importer.assert_called_once()
        expected_queries = 3
        assert extract.call_count == expected_queries


def test_cached_unsupported_forest_translates_diagnostics_in_current_row_order() -> None:
    @equation
    def other_product(x: float, y: float, q: float) -> bool:
        return x * y == q

    rows = (QualifiedEquation(product), QualifiedEquation(other_product))
    blocks = tuple(QualifiedBlock(order, ("x", "y")) for order in (rows, tuple(reversed(rows))))
    with (
        symbolic_compiler_scope(),
        patch.object(_linear_block, "as_affine", side_effect=AssertionError("Python affine extraction")),
        patch.object(
            NativeEquationForest, "classify", autospec=True, side_effect=NativeEquationForest.classify
        ) as extract,
    ):
        for block in blocks:
            with pytest.raises(BiltLinearBlockError, match=block.rows[0].label) as error:
                extract_qualified_linear_block(block)
            assert isinstance(error.value.__cause__, AffineAnalysisError)
        extract.assert_called_once()


def test_native_rejection_retains_qualified_diagnostic_order_without_python() -> None:
    @equation
    def unsupported_selection(x: Tensor, y: Tensor, index: int) -> bool:
        return x == y.isel(AXIS, index)

    @equation
    def nonlinear(x: Tensor, y: Tensor, p: Tensor) -> bool:
        return x * y == p

    rows = (QualifiedEquation(unsupported_selection, ("inner",)), QualifiedEquation(nonlinear, ("inner",)))
    blocks = tuple(QualifiedBlock(order, ("inner.x", "inner.y")) for order in (rows, tuple(reversed(rows))))
    expected = []
    with symbolic_compiler_scope(native_affine=False):
        for block in blocks:
            with pytest.raises(BiltLinearBlockError) as error:
                classify_coupled_block(block)
            expected.append((str(error.value), str(error.value.__cause__)))

    with (
        symbolic_compiler_scope(native_affine=True),
        patch.object(_linear_block, "as_affine", side_effect=AssertionError("Python affine extraction")),
        patch.object(
            _linear_operator, "_validate_operator_rows", side_effect=AssertionError("Separate tensor validation")
        ),
        patch.object(
            NativeEquationForest, "classify", autospec=True, side_effect=NativeEquationForest.classify
        ) as queries,
    ):
        for block, diagnostic in zip(blocks, expected, strict=True):
            with pytest.raises(BiltLinearBlockError, match=block.rows[0].label) as error:
                classify_coupled_block(block)
            assert isinstance(error.value.__cause__, AffineAnalysisError)
            assert (str(error.value), str(error.value.__cause__)) == diagnostic
        queries.assert_called_once()


def test_reference_tensor_validation_reuses_native_forest_and_row_order() -> None:
    @equation
    def selection(x: Tensor, y: Tensor, index: int) -> bool:
        return x == y.isel(AXIS, index)

    @equation
    def nonlinear(x: Tensor, y: Tensor, p: Tensor) -> bool:
        return x * y == p

    rows = (QualifiedEquation(selection), QualifiedEquation(nonlinear))
    blocks = tuple(QualifiedBlock(order, ("x", "y")) for order in (rows, tuple(reversed(rows))))
    with (
        symbolic_compiler_scope(native_affine=False),
        patch.object(NativeEquationForest, "classify", side_effect=AssertionError("Native affine strategy")),
        patch.object(
            NativeEquationForest, "operator_errors", autospec=True, side_effect=NativeEquationForest.operator_errors
        ) as validate,
    ):
        for block in blocks:
            with pytest.raises(BiltLinearBlockError, match=block.rows[0].label) as error:
                classify_coupled_block(block)
            assert isinstance(error.value.__cause__, AffineAnalysisError)
        validate.assert_called_once()


def test_earlier_tensor_rejection_precedes_invalid_later_row() -> None:
    @transform
    def y(p: float) -> float:
        return p

    block = PlanBlock((PlanStep(product, "x"), PlanStep(y, "y")), is_cyclic=True)
    for native_affine in (False, True):
        with (
            symbolic_compiler_scope(native_affine=native_affine),
            pytest.raises(
                BiltLinearBlockError, match="Cannot extract supported linear tensor operators for 'product'"
            ) as error,
        ):
            classify_coupled_block(block)
        assert isinstance(error.value.__cause__, AffineAnalysisError)


def test_indeterminate_native_result_replays_reference() -> None:
    block = PlanBlock((PlanStep(balance, "x"), PlanStep(feedback, "y")), is_cyclic=True)
    with symbolic_compiler_scope(native_affine=False):
        expected = extract_linear_block(block)
    with (
        patch.object(NativeEquationForest, "classify", return_value=None) as native,
        patch.object(_linear_block, "as_affine", wraps=_linear_block.as_affine) as reference,
    ):
        assert extract_linear_block(block) == expected
        native.assert_called_once()
        assert reference.called


def test_default_coupled_nonlinear_rejection_does_not_replay_affine() -> None:
    block = PlanBlock((PlanStep(product, "x"), PlanStep(feedback, "y")), is_cyclic=True)
    with patch.object(_linear_block, "as_affine", side_effect=AssertionError("Python affine extraction")):
        assert isinstance(classify_coupled_block(block, allow_nonlinear=True), ResidualBlock)


def test_compiler_projects_scalar_and_smaller_block_from_existing_forest() -> None:
    first, second = (source.__bilt_equation_tree__ for source in (balance, feedback))
    expected = isolate(first, Expr.symbol("x"))
    expected_smaller = NativeEquationForest.from_equations((first,)).classify(("x",))
    with (
        symbolic_compiler_scope() as session,
        patch.object(NativeExpressionGraph, "from_trees", wraps=NativeExpressionGraph.from_trees) as importer,
        patch.object(
            NativeEquationForest, "project_rows", autospec=True, side_effect=NativeEquationForest.project_rows
        ) as project,
    ):
        assert session.classify((first, second), ("x", "y")) is not None
        assert isolate(first, Expr.symbol("x")).as_tree() is expected.as_tree()
        assert session.classify((first,), ("x",)) == expected_smaller
        importer.assert_called_once()
        project.assert_called_once()
        assert session.equation_forest(first).graph.dag.node_count < project.call_args.args[0].graph.dag.node_count


def test_overlapping_forests_extend_only_shared_rows_and_preserve_verdict_order() -> None:
    first, second, third = (source.__bilt_equation_tree__ for source in (balance, feedback, product))
    rows = (third, second, third)
    expected = NativeEquationForest.from_equations(rows).classify(("x", "y"))
    assert expected is not None
    assert expected.affine is None
    with (
        symbolic_compiler_scope() as session,
        patch.object(NativeExpressionGraph, "from_trees", wraps=NativeExpressionGraph.from_trees) as importer,
        patch.object(
            NativeEquationForest, "project_rows", autospec=True, side_effect=NativeEquationForest.project_rows
        ) as project,
        patch.object(
            NativeEquationForest, "extend_equations", autospec=True, side_effect=NativeEquationForest.extend_equations
        ) as extend,
    ):
        assert session.classify((first, second), ("x", "y")) is not None
        assert session.classify(rows, ("x", "y")) == expected
        assert session.operator_errors(rows, ("x", "y")) == expected.operator_errors
        importer.assert_called_once()
        project.assert_called_once()
        extend.assert_called_once()
        # A superset extension can retain the complete smaller source prefix.
        session.classify((first, second, third), ("x", "y"))
        importer.assert_called_once()
        expected_extensions = 2
        assert extend.call_count == expected_extensions
