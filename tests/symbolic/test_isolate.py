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
from bilt.symbolic._expressions import Expr, tensor_symbol_expr
from bilt.symbolic._isolation import _isolate as isolation
from bilt.symbolic._isolation._isolate import _isolate_affine_reference, isolate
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
    with patch.object(isolation, "_isolate_affine", _isolate_affine_reference):
        expected = isolate(equation, x)
    with (
        patch.object(NativeExpressionGraph, "from_trees", wraps=NativeExpressionGraph.from_trees) as importer,
        patch.object(isolation, "_isolate_affine_reference", side_effect=AssertionError("Python affine isolation")),
    ):
        actual = isolate(equation, x)
        importer.assert_called_once()
    assert actual.as_tree() is expected.as_tree()
    assert actual.target is x


def test_single_occurrence_does_not_enter_affine_compiler() -> None:
    x, a, b = (Expr.symbol(name) for name in ("x", "a", "b"))
    with patch.object(NativeEquationForest, "from_equations", side_effect=AssertionError("Affine compiler")):
        assert isolate(a * x == b, x).as_tree() is (x == make_mul(b, make_inv(a)))


@pytest.mark.parametrize("nonlinear", (True, False))
def test_native_isolation_preserves_errors_without_reference_replay(*, nonlinear: bool) -> None:
    x, y = Expr.symbol("x"), Expr.symbol("y")
    equation = (x * x == y) if nonlinear else (x + y == x)
    with (
        patch.object(isolation, "_isolate_affine", _isolate_affine_reference),
        pytest.raises(BiltUnsupportedIsolationError) as reference,
    ):
        isolate(equation, x)
    with (
        patch.object(isolation, "_isolate_affine_reference", side_effect=AssertionError("Python affine isolation")),
        pytest.raises(BiltUnsupportedIsolationError) as native,
    ):
        isolate(equation, x)
    assert str(native.value) == str(reference.value)
    assert type(native.value.__cause__) is type(reference.value.__cause__)
    assert str(native.value.__cause__) == str(reference.value.__cause__)


def test_native_isolation_preserves_relation_identity() -> None:
    x, a, b = (Expr.symbol(name) for name in ("x", "a", "b"))
    equation = relation_tree("<=", (x + a * x).rep, b.rep)
    with patch.object(isolation, "_isolate_affine", _isolate_affine_reference):
        expected = isolate(equation, x)
    actual = isolate(equation, x)
    assert actual.relation_head is equation.head
    assert actual.as_tree() is expected.as_tree()


def test_indeterminate_native_isolation_uses_reference_arithmetic() -> None:
    class CustomInt(int):
        __slots__ = ()

    x = Expr.symbol("x")
    custom = Tree(ops.Atom(ops.IntType, CustomInt(987_654_323)))
    equation = equality_tree(Tree(ops.ADD, (x.rep, x.rep)), custom)
    with patch.object(isolation, "_isolate_affine", _isolate_affine_reference):
        expected = isolate(equation, x)
    with patch.object(isolation, "_isolate_affine_reference", wraps=_isolate_affine_reference) as reference:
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
        with patch.object(isolation, "_isolate_affine", _isolate_affine_reference):
            try:
                expected_tree = isolate(equation, x).as_tree()
            except BiltUnsupportedIsolationError as error:
                expected_error = (str(error), str(error.__cause__))
            else:
                expected_error = None
        with patch.object(
            isolation, "_isolate_affine_reference", side_effect=AssertionError("Python affine isolation")
        ):
            if expected_error is None:
                assert isolate(equation, x).as_tree() is expected_tree
            else:
                with pytest.raises(BiltUnsupportedIsolationError) as native:
                    isolate(equation, x)
                assert (str(native.value), str(native.value.__cause__)) == expected_error
