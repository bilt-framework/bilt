import random
from unittest.mock import patch

import pytest

from bilt._native import NativeDag
from bilt.symbolic import _atoms as ops
from bilt.symbolic._algebra._affine import AffineAnalysisError, as_affine, subtract_affine
from bilt.symbolic._algebra._expr_ops import negate, zero
from bilt.symbolic._native_ir import AffineRows, NativeAffineForest, NativeExpressionGraph
from bilt.symbolic._tree import Tree, equality_tree, float_tree, int_tree, symbol_tree


def _extract_affine_rows(equations: tuple[Tree, ...], unknowns: tuple[str, ...]) -> AffineRows | None:
    return NativeAffineForest.from_equations(equations).extract(unknowns)


def test_affine_rows_match_reference_arithmetic_and_preserve_identity() -> None:
    x, y, a, b, p = (symbol_tree(name) for name in ("x", "y", "a", "b", "p"))
    unknowns = ("y", "x")
    # Odd floating values, an arbitrary-sized integer, and deliberately
    # unsimplified external subgraphs must keep the Python representation.
    opaque = Tree(ops.AtomType("External")(("opaque", 7)))
    external = Tree(ops.POW, (a, int_tree(2)))
    shared = Tree(ops.ADD, (Tree(ops.MUL, (external, x)), y, b))
    factor = Tree(ops.MUL, (Tree(ops.INV, (Tree(ops.INV, (a,)),)), float_tree(2.5)))
    equations = (
        equality_tree(Tree(ops.MUL, (factor, shared)), Tree(ops.ADD, (x, p))),
        equality_tree(Tree(ops.NEG, (shared,)), Tree(ops.NEG, (Tree(ops.NEG, (y,)),))),
        equality_tree(shared, shared),
        equality_tree(Tree(ops.ADD, (x, x, Tree(ops.MUL, (int_tree(0), y)))), opaque),
        equality_tree(Tree(ops.MUL, (int_tree(2**200), x)), float_tree(-0.0)),
        equality_tree(Tree(ops.MUL, (float_tree(1.0), y)), p),
    )

    forms = tuple(
        subtract_affine(as_affine(row.left, frozenset(unknowns)), as_affine(row.right, frozenset(unknowns)))
        for row in equations
    )
    expected = (
        tuple(tuple(form.coefficients.get(name, zero()) for name in unknowns) for form in forms),
        tuple(negate(form.constant) for form in forms),
    )
    with patch.object(NativeExpressionGraph, "from_trees", wraps=NativeExpressionGraph.from_trees) as importer:
        actual = _extract_affine_rows(equations, unknowns)
        importer.assert_called_once()
    assert actual == expected
    assert actual is not None
    coefficients, rhs = actual
    assert coefficients[2] == (zero(), zero())
    assert rhs[2] is zero()
    assert rhs[3] is opaque
    assert coefficients[4][1] is int_tree(2**200)


@pytest.mark.parametrize("operator", (ops.MUL, ops.POW, ops.WHERE))
def test_unsupported_unknown_dependent_operations_request_replay(operator: ops.Atom) -> None:
    x, y = symbol_tree("x"), symbol_tree("y")
    root = equality_tree(Tree(operator, (x, y)), int_tree(0))
    assert _extract_affine_rows((root,), ("x", "y")) is None


def test_repeated_dependent_child_is_not_mistaken_for_one_factor() -> None:
    x = symbol_tree("x")
    root = equality_tree(Tree(ops.MUL, (x, x)), int_tree(0))
    assert _extract_affine_rows((root,), ("x",)) is None


def test_custom_numeric_payload_requests_python_replay() -> None:
    class CustomInt(int):
        __slots__ = ()

    # Use a unique value to avoid the shared atom cache returning an ordinary int.
    custom = Tree(ops.Atom(ops.IntType, CustomInt(987_654_321)))
    root = equality_tree(symbol_tree("x"), custom)
    assert _extract_affine_rows((root,), ("x",)) is None


def test_native_affine_api_rejects_invalid_column_mapping() -> None:
    dag = NativeDag([("integer", "0x0")], [(0, [])], [0])
    with pytest.raises(ValueError, match="Invalid affine column mapping"):
        dag.affine_rows([])
    with pytest.raises(ValueError, match="Invalid affine column mapping"):
        dag.affine_rows([0])


def test_generated_small_expressions_match_python_or_request_replay() -> None:
    rng = random.Random(927)  # noqa: S311 - deterministic algebra corpus
    names = ("x", "y")
    symbols = frozenset(names)
    leaves = (
        *(symbol_tree(name) for name in (*names, "a", "b")),
        *(int_tree(value) for value in (0, 1, -1, 2, 2**100)),
        *(float_tree(value) for value in (0.0, 1.0, 2.5, -2.5)),
    )

    def generate(depth: int) -> Tree:
        leaf_probability = 0.3
        if depth == 0 or rng.random() < leaf_probability:
            return rng.choice(leaves)
        head = rng.choice((ops.ADD, ops.MUL, ops.NEG, ops.INV, ops.POW))
        count = rng.choice((1, 2, 3)) if head in (ops.ADD, ops.MUL) else 2 if head is ops.POW else 1
        return Tree(head, tuple(generate(depth - 1) for _ in range(count)))

    for _ in range(2_000):
        equation = equality_tree(generate(4), generate(4))
        actual = _extract_affine_rows((equation,), names)
        try:
            form = subtract_affine(as_affine(equation.left, symbols), as_affine(equation.right, symbols))
        except AffineAnalysisError:
            assert actual is None, equation
        else:
            expected = ((tuple(form.coefficients.get(name, zero()) for name in names),), (negate(form.constant),))
            assert actual == expected, equation
