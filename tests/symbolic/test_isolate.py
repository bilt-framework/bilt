import random
from unittest.mock import patch

import pytest

from bilt.errors import (
    BiltTargetNotFoundError,
    BiltUnsupportedIsolationError,
)
from bilt.symbolic import _atoms as ops
from bilt.symbolic._algebra._expr_ops import (
    make_add,
    make_inv,
    make_mul,
    make_neg,
    same_tree,
)
from bilt.symbolic._axes import Axis
from bilt.symbolic._expressions import Expr, conditional_expr, tensor_symbol_expr
from bilt.symbolic._isolation import _isolate as isolation
from bilt.symbolic._isolation._isolate import _isolate_reference, isolate
from bilt.symbolic._native_ir import NativeEquationForest, NativeExpressionGraph
from bilt.symbolic._tree import Tree, equality_tree, float_tree, int_tree, relation_tree, symbol_tree


def assert_same_tree(left: Tree, right: Tree) -> None:
    assert same_tree(left, right)


def test_isolate_already_isolated() -> None:
    x = Expr.symbol("x")
    y = Expr.symbol("y")

    actual = isolate(x == y, x)

    assert_same_tree(actual.as_tree(), x == y)


def test_isolate_swaps_sides_when_target_is_rhs() -> None:
    x = Expr.symbol("x")
    y = Expr.symbol("y")

    actual = isolate(y == x, x)

    assert_same_tree(actual.as_tree(), x == y)


def test_isolate_additive_term() -> None:
    x = Expr.symbol("x")
    a = Expr.symbol("a")
    y = Expr.symbol("y")

    actual = isolate(make_add(x, a) == y, x)

    expected_rhs = make_add(y, make_neg(a))
    assert_same_tree(actual.as_tree(), x == expected_rhs)


def test_isolate_additive_term_after_swapping_sides() -> None:
    x = Expr.symbol("x")
    a = Expr.symbol("a")
    y = Expr.symbol("y")

    actual = isolate(y == make_add(x, a), x)

    expected_rhs = make_add(y, make_neg(a))
    assert_same_tree(actual.as_tree(), x == expected_rhs)


def test_isolate_multiplicative_factor() -> None:
    x = Expr.symbol("x")
    a = Expr.symbol("a")
    y = Expr.symbol("y")

    actual = isolate(make_mul(a, x) == y, x)

    expected_rhs = make_mul(y, make_inv(a))
    assert_same_tree(actual.as_tree(), x == expected_rhs)


def test_isolate_multiplicative_factor_after_swapping_sides() -> None:
    x = Expr.symbol("x")
    a = Expr.symbol("a")
    y = Expr.symbol("y")

    actual = isolate(y == make_mul(a, x), x)

    expected_rhs = make_mul(y, make_inv(a))
    assert_same_tree(actual.as_tree(), x == expected_rhs)


def test_isolate_nested_add_inside_mul() -> None:
    x = Expr.symbol("x")
    a = Expr.symbol("a")
    b = Expr.symbol("b")
    y = Expr.symbol("y")

    actual = isolate(make_mul(a, make_add(x, b)) == y, x)

    expected_rhs = make_add(make_mul(y, make_inv(a)), make_neg(b))
    assert_same_tree(actual.as_tree(), x == expected_rhs)


def test_isolate_nested_add_inside_mul_after_swapping_sides() -> None:
    x = Expr.symbol("x")
    a = Expr.symbol("a")
    b = Expr.symbol("b")
    y = Expr.symbol("y")

    actual = isolate(y == make_mul(a, make_add(x, b)), x)

    expected_rhs = make_add(make_mul(y, make_inv(a)), make_neg(b))
    assert_same_tree(actual.as_tree(), x == expected_rhs)


def test_isolate_raises_when_target_missing() -> None:
    x = Expr.symbol("x")
    a = Expr.symbol("a")
    y = Expr.symbol("y")

    with pytest.raises(BiltTargetNotFoundError):
        isolate(a == y, x)


def test_isolate_raises_when_target_cancels() -> None:
    x = Expr.symbol("x")
    a = Expr.symbol("a")

    with pytest.raises(BiltUnsupportedIsolationError, match="cancels"):
        isolate(make_add(x, a) == x, x)


def test_isolate_affine_target_occurring_more_than_once() -> None:
    x = Expr.symbol("x")
    y = Expr.symbol("y")

    actual = isolate(make_add(x, x) == y, x)

    two = make_add(
        Expr(int_tree(1)),
        Expr(int_tree(1)),
    )
    expected_rhs = make_mul(y, make_inv(two))
    assert_same_tree(actual.as_tree(), x == expected_rhs)


def test_isolate_affine_target_on_both_sides_with_constant_difference() -> None:
    x = Expr.symbol("x")
    a = Expr.symbol("a")
    b = Expr.symbol("b")
    c = Expr.symbol("c")
    d = Expr.symbol("d")

    actual = isolate(
        make_add(make_mul(a, x), b) == make_add(make_mul(c, x), d),
        x,
    )

    expected_rhs = make_mul(
        make_neg(make_add(b, make_neg(d))),
        make_inv(make_add(a, make_neg(c))),
    )
    assert_same_tree(actual.as_tree(), x == expected_rhs)


def test_isolate_raises_when_repeated_target_is_nonlinear() -> None:
    x = Expr.symbol("x")
    y = Expr.symbol("y")

    with pytest.raises(BiltUnsupportedIsolationError, match="not affine"):
        isolate(make_mul(x, x) == y, x)


def test_isolate_allows_mean_on_rhs() -> None:
    time = Axis("time")
    x = tensor_symbol_expr("x")
    y = Expr.symbol("y")

    # Keep the requested orientation explicit across Expr/TensorExpr comparisons.
    equation = relation_tree("==", y.tree, x.mean(time).tree)
    actual = isolate(equation, y)

    assert_same_tree(actual.as_tree(), equation)


def test_isolate_rearranges_around_mean() -> None:
    time = Axis("time")
    x = tensor_symbol_expr("x")
    a = Expr.symbol("a")
    y = Expr.symbol("y")

    equation = relation_tree("==", y.tree, (a + x.mean(time)).tree)
    actual = isolate(equation, a)

    expected_rhs = y - x.mean(time)
    assert_same_tree(actual.as_tree(), relation_tree("==", a.tree, expected_rhs.tree))


def test_isolate_cannot_invert_mean() -> None:
    time = Axis("time")
    x = tensor_symbol_expr("x")
    y = Expr.symbol("y")

    with pytest.raises(BiltUnsupportedIsolationError):
        isolate(y == x.mean(time), x)


def test_repeated_target_isolated_natively_with_one_import() -> None:
    x, a, b, c, d = (Expr.symbol(name) for name in ("x", "a", "b", "c", "d"))
    equation = a * x + b == c * x + d
    expected = _isolate_reference(equation, x)
    with (
        patch.object(NativeExpressionGraph, "from_trees", wraps=NativeExpressionGraph.from_trees) as importer,
        patch.object(isolation, "_isolate_reference", side_effect=AssertionError("Python affine isolation")),
    ):
        actual = isolate(equation, x)
        importer.assert_called_once()
    assert actual.as_tree() is expected.as_tree()
    assert actual.target is x


def test_single_occurrence_uses_unified_scalar_query() -> None:
    x, a, b = (Expr.symbol(name) for name in ("x", "a", "b"))
    with (
        patch.object(
            NativeEquationForest, "isolate_scalar", autospec=True, side_effect=NativeEquationForest.isolate_scalar
        ) as native,
        patch.object(isolation, "_isolate_reference", side_effect=AssertionError("Python isolation")),
    ):
        assert isolate(a * x == b, x).as_tree() is (x == make_mul(b, make_inv(a)))
        native.assert_called_once()


@pytest.mark.parametrize("nonlinear", (True, False))
def test_native_isolation_preserves_errors_without_reference_replay(*, nonlinear: bool) -> None:
    x, y = Expr.symbol("x"), Expr.symbol("y")
    equation = (x * x == y) if nonlinear else (x + y == x)
    with pytest.raises(BiltUnsupportedIsolationError) as reference:
        _isolate_reference(equation, x)
    with (
        patch.object(isolation, "_isolate_reference", side_effect=AssertionError("Python affine isolation")),
        pytest.raises(BiltUnsupportedIsolationError) as native,
    ):
        isolate(equation, x)
    assert str(native.value) == str(reference.value)
    assert type(native.value.__cause__) is type(reference.value.__cause__)
    assert str(native.value.__cause__) == str(reference.value.__cause__)


def test_native_isolation_preserves_relation_identity() -> None:
    x, a, b = (Expr.symbol(name) for name in ("x", "a", "b"))
    equation = relation_tree("<=", (x + a * x).rep, b.rep)
    expected = _isolate_reference(equation, x)
    actual = isolate(equation, x)
    assert actual.relation_head is equation.head
    assert actual.as_tree() is expected.as_tree()


def test_indeterminate_native_isolation_uses_reference_arithmetic() -> None:
    class CustomInt(int):
        __slots__ = ()

    x = Expr.symbol("x")
    custom = Tree(ops.Atom(ops.IntType, CustomInt(987_654_323)))
    equation = equality_tree(Tree(ops.ADD, (x.rep, x.rep)), custom)
    expected = _isolate_reference(equation, x)
    with patch.object(isolation, "_isolate_reference", wraps=_isolate_reference) as reference:
        assert isolate(equation, x).as_tree() is expected.as_tree()
        reference.assert_called_once()


def test_generated_scalar_isolation_matches_python_reference() -> None:
    rng = random.Random(760)  # noqa: S311 - deterministic symbolic differential test
    x = Expr.symbol("x")
    leaves = (x.rep, symbol_tree("a"), symbol_tree("b"), int_tree(0), int_tree(1), float_tree(1.0), int_tree(2))

    def generate(depth: int) -> Tree:
        if depth == 0 or rng.randrange(4) == 0:
            return rng.choice(leaves)
        head = rng.choice((ops.ADD, ops.MUL, ops.INV, ops.NEG, ops.POW))
        arity = 1 if head in (ops.NEG, ops.INV) else 2
        return Tree(head, tuple(generate(depth - 1) for _ in range(arity)))

    for _ in range(500):
        equation = equality_tree(Tree(ops.ADD, (x.rep, x.rep, generate(3))), generate(3))
        expected_tree = None
        try:
            expected_tree = _isolate_reference(equation, x).as_tree()
        except BiltUnsupportedIsolationError as error:
            expected_error = (str(error), str(error.__cause__))
        else:
            expected_error = None
        with patch.object(isolation, "_isolate_reference", side_effect=AssertionError("Python affine isolation")):
            if expected_error is None:
                assert isolate(equation, x).as_tree() is expected_tree
            else:
                with pytest.raises(BiltUnsupportedIsolationError) as native:
                    isolate(equation, x)
                assert (str(native.value), str(native.value.__cause__)) == expected_error


@pytest.mark.parametrize("swap_sides", (False, True))
def test_already_isolated_leaf_does_not_import_graph(*, swap_sides: bool) -> None:
    x, a, b = (Expr.symbol(name) for name in ("x", "a", "b"))
    equation = relation_tree("==", (a + b).rep, x.rep) if swap_sides else (x == a + b)
    with patch.object(NativeExpressionGraph, "from_trees", side_effect=AssertionError("Unnecessary graph import")):
        assert isolate(equation, x).as_tree() is (x == a + b)


def test_inverse_rules_are_native_with_one_import() -> None:
    x, a, b, c = (Expr.symbol(name) for name in ("x", "a", "b", "c"))
    equation = relation_tree("==", c.rep, (a * make_inv(make_neg(x + b))).rep)
    expected = _isolate_reference(equation, x)
    with (
        patch.object(NativeExpressionGraph, "from_trees", wraps=NativeExpressionGraph.from_trees) as importer,
        patch.object(isolation, "_isolate_reference", side_effect=AssertionError("Python inverse rules")),
    ):
        actual = isolate(equation, x)
        importer.assert_called_once()
    assert actual.as_tree() is expected.as_tree()
    assert actual.target is x


def test_inverse_rules_preserve_composite_target_and_relation() -> None:
    x, a, b, c = (Expr.symbol(name) for name in ("x", "a", "b", "c"))
    target = Expr(Tree(ops.POW, (a.rep, b.rep)))
    equation = relation_tree("<=", (target * x).rep, c.rep)
    expected = _isolate_reference(equation, target)
    with patch.object(isolation, "_isolate_reference", side_effect=AssertionError("Python inverse rules")):
        actual = isolate(equation, target)
    assert actual.as_tree() is expected.as_tree()
    assert actual.target is target
    assert actual.relation_head is equation.head


def test_inverse_unsupported_preserves_intermediate_diagnostic() -> None:
    x, a, b = (Expr.symbol(name) for name in ("x", "a", "b"))
    equation = a * x**2 == b
    with pytest.raises(BiltUnsupportedIsolationError) as reference:
        _isolate_reference(equation, x)
    with (
        patch.object(isolation, "_isolate_reference", side_effect=AssertionError("Python inverse rules")),
        pytest.raises(BiltUnsupportedIsolationError) as native,
    ):
        isolate(equation, x)
    assert str(native.value) == str(reference.value)


def test_inverse_indeterminate_uses_reference() -> None:
    x, a, b = (Expr.symbol(name) for name in ("x", "a", "b"))
    equation = a * x == b
    with (
        patch.object(NativeEquationForest, "isolate_scalar", return_value=None),
        patch.object(isolation, "_isolate_reference", wraps=_isolate_reference) as reference,
    ):
        assert isolate(equation, x).as_tree() is (x == make_mul(b, make_inv(a)))
        reference.assert_called_once()


def test_generated_inverse_isolation_matches_reference() -> None:
    rng = random.Random(761)  # noqa: S311 - deterministic symbolic differential test
    x = Expr.symbol("x")
    leaves = (symbol_tree("a"), symbol_tree("b"), int_tree(0), int_tree(1), float_tree(1.0), int_tree(2))

    def independent(depth: int) -> Tree:
        if depth == 0 or rng.randrange(3) == 0:
            return rng.choice(leaves)
        head = rng.choice((ops.ADD, ops.MUL, ops.POW, ops.NEG, ops.INV))
        arity = 1 if head in (ops.NEG, ops.INV) else 2
        return Tree(head, tuple(independent(depth - 1) for _ in range(arity)))

    for _ in range(500):
        dependent = x.rep
        for _ in range(rng.randint(1, 6)):
            head = rng.choice((ops.ADD, ops.MUL, ops.NEG, ops.INV, ops.POW))
            if head in (ops.NEG, ops.INV):
                dependent = Tree(head, (dependent,))
            else:
                args = [dependent, independent(2)]
                if rng.randrange(2):
                    args.reverse()
                dependent = Tree(head, tuple(args))
        rhs = independent(3)
        equation = equality_tree(dependent, rhs) if rng.randrange(2) else equality_tree(rhs, dependent)

        expected_tree = None
        try:
            expected_tree = _isolate_reference(equation, x).as_tree()
        except BiltUnsupportedIsolationError as error:
            expected_error = str(error)
        else:
            expected_error = None
        with patch.object(isolation, "_isolate_reference", side_effect=AssertionError("Python inverse rules")):
            if expected_error is None:
                assert isolate(equation, x).as_tree() is expected_tree
            else:
                with pytest.raises(BiltUnsupportedIsolationError) as native:
                    isolate(equation, x)
                assert str(native.value) == expected_error


def test_native_inverse_rejects_conditional_before_normalisation() -> None:
    x, a, b, c = (Expr.symbol(name) for name in ("x", "a", "b", "c"))
    equation = conditional_expr(a > 0, x, b) == c
    with pytest.raises(BiltUnsupportedIsolationError) as reference:
        _isolate_reference(equation, x)
    with (
        patch.object(isolation, "_isolate_reference", side_effect=AssertionError("Python preflight")),
        pytest.raises(BiltUnsupportedIsolationError) as native,
    ):
        isolate(equation, x)
    assert str(native.value) == str(reference.value)


def test_repeated_target_with_nested_normalisation_uses_one_import() -> None:
    x, a, b, c = (Expr.symbol(name) for name in ("x", "a", "b", "c"))
    nested = Tree(ops.ADD, (x.rep, Tree(ops.ADD, ((a * x).rep, b.rep))))
    equation = equality_tree(nested, c.rep)
    expected = _isolate_reference(equation, x)
    with (
        patch.object(NativeExpressionGraph, "from_trees", wraps=NativeExpressionGraph.from_trees) as importer,
        patch.object(isolation, "_isolate_reference", side_effect=AssertionError("Python isolation")),
    ):
        assert isolate(equation, x).as_tree() is expected.as_tree()
        importer.assert_called_once()


def test_normalised_nonlinear_diagnostic_is_exported() -> None:
    x, a, b = (Expr.symbol(name) for name in ("x", "a", "b"))
    nested = Tree(ops.MUL, (x.rep, Tree(ops.MUL, (a.rep, x.rep))))
    equation = equality_tree(nested, b.rep)
    with pytest.raises(BiltUnsupportedIsolationError) as reference:
        _isolate_reference(equation, x)
    with (
        patch.object(isolation, "_isolate_reference", side_effect=AssertionError("Python isolation")),
        pytest.raises(BiltUnsupportedIsolationError) as native,
    ):
        isolate(equation, x)
    assert str(native.value) == str(reference.value)
    assert str(native.value.__cause__) == str(reference.value.__cause__)


def test_missing_leaf_target_is_reported_natively() -> None:
    x, a, b = (Expr.symbol(name) for name in ("x", "a", "b"))
    equation = a == b
    with (
        patch.object(isolation, "_isolate_reference", side_effect=AssertionError("Python isolation")),
        pytest.raises(BiltTargetNotFoundError, match="does not occur"),
    ):
        isolate(equation, x)


def test_absent_compound_target_can_be_created_by_normalisation() -> None:
    x, a, b = (Expr.symbol(name) for name in ("x", "a", "b"))
    target = Expr(Tree(ops.ADD, (x.rep, a.rep)))
    equation = equality_tree(Tree(ops.ADD, (Tree(ops.ADD, (x.rep,)), a.rep)), b.rep)
    expected = _isolate_reference(equation, target)
    with patch.object(isolation, "_isolate_reference", wraps=_isolate_reference) as reference:
        assert isolate(equation, target).as_tree() is expected.as_tree()
        reference.assert_called_once()


def test_repeated_compound_target_is_rejected_natively() -> None:
    a, b, c = (Expr.symbol(name) for name in ("a", "b", "c"))
    target = Expr(Tree(ops.POW, (a.rep, b.rep)))
    equation = equality_tree(Tree(ops.ADD, (target.rep, target.rep)), c.rep)
    with (
        patch.object(isolation, "_isolate_reference", side_effect=AssertionError("Python isolation")),
        pytest.raises(BiltUnsupportedIsolationError, match="requires a symbolic target"),
    ):
        isolate(equation, target)


def test_masked_guard_handles_deep_shared_dag() -> None:
    x, a, b = (Expr.symbol(name) for name in ("x", "a", "b"))
    shared = conditional_expr(a > 0, x, b).rep
    for _ in range(64):
        shared = Tree(ops.POW, (shared, shared))
    equation = equality_tree(shared, a.rep)
    with (
        patch.object(isolation, "_isolate_reference", side_effect=AssertionError("Python isolation")),
        pytest.raises(BiltUnsupportedIsolationError, match="conditional or masked selection"),
    ):
        isolate(equation, x)
