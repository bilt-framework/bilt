import random
from unittest.mock import patch

import pytest

from bilt import axis
from bilt._native import NativeDag
from bilt.core._structural_analysis._linear_operator import validate_linear_operators
from bilt.symbolic import _atoms as ops
from bilt.symbolic._algebra._affine import AffineAnalysisError, as_affine, native_affine_error, subtract_affine
from bilt.symbolic._algebra._expr_ops import negate, zero
from bilt.symbolic._native_ir import AffineFailure, AffineRows, NativeEquationForest, NativeExpressionGraph
from bilt.symbolic._tree import Tree, coordinate_tree, equality_tree, float_tree, int_tree, named_axis_tree, symbol_tree


def _extract_affine_rows(equations: tuple[Tree, ...], unknowns: tuple[str, ...]) -> AffineRows | None:
    result = NativeEquationForest.from_equations(equations).classify(unknowns)
    return result.affine if result is not None else None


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
        dag.classify_rows([])
    with pytest.raises(ValueError, match="Invalid affine column mapping"):
        dag.classify_rows([0])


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
        result = NativeEquationForest.from_equations((equation,)).classify(names)
        assert result is not None
        actual = result.affine
        try:
            form = subtract_affine(as_affine(equation.left, symbols), as_affine(equation.right, symbols))
        except AffineAnalysisError as reference:
            assert actual is None, equation
            failure = result.affine_failures[0]
            assert failure is not None
            assert str(native_affine_error(failure, names)) == str(reference)  # noqa: PT017 - differential check
        else:
            expected = ((tuple(form.coefficients.get(name, zero()) for name in names),), (negate(form.constant),))
            assert actual == expected, equation


def test_tensor_classification_matches_reference_for_generated_expressions() -> None:
    """Check complete receiver traversal and first rejection, not just acceptance."""
    rng = random.Random(754)  # noqa: S311 - deterministic algebra corpus
    x, y, external = (symbol_tree(name) for name in ("x", "y", "external"))
    axis_leaf = named_axis_tree(axis("native_operator"))
    coordinate = coordinate_tree("reference")
    leaves = (x, y, external, int_tree(0), float_tree(0.5))
    symbols = frozenset({"x", "y"})

    def generate(depth: int) -> Tree:
        if depth == 0:
            return rng.choice(leaves)
        child = generate(depth - 1)
        operator = rng.choice(
            (
                ops.SUM,
                ops.MEAN,
                ops.GROUP_SUM,
                ops.MIN,
                ops.MAX,
                ops.PROD,
                ops.ADD,
                ops.MUL,
                ops.NEG,
                ops.ISEL,
                ops.SEL,
                ops.POW,
            )
        )
        if operator in (ops.SUM, ops.MEAN, ops.MIN, ops.MAX, ops.PROD):
            return Tree(operator, (child, axis_leaf))
        if operator is ops.GROUP_SUM:
            return Tree(operator, (child, axis_leaf, axis_leaf))
        if operator in (ops.ISEL, ops.SEL):
            selector = rng.choice((coordinate, int_tree(1), x, external))
            return Tree(operator, (child, axis_leaf, selector))
        if operator is ops.NEG:
            return Tree(operator, (child,))
        return Tree(operator, (child, generate(depth - 1)))

    # Include every supported operator explicitly alongside mixed nesting,
    # independent nonlinear subtrees, variable selectors, and two-sided errors.
    expressions = (
        Tree(ops.SUM, (x, axis_leaf)),
        Tree(ops.MEAN, (x, axis_leaf)),
        Tree(ops.GROUP_SUM, (x, axis_leaf, axis_leaf)),
        Tree(ops.ISEL, (x, axis_leaf, int_tree(-1))),
        Tree(ops.SEL, (x, axis_leaf, coordinate)),
        Tree(ops.ISEL, (x, axis_leaf, external)),
        Tree(ops.SEL, (x, axis_leaf, x)),
        *(generate(3) for _ in range(500)),
    )
    equations = tuple(equality_tree(expr, expressions[-index - 1]) for index, expr in enumerate(expressions))
    result = NativeEquationForest.from_equations(equations).classify(("x", "y"))
    assert result is not None
    assert result.affine is None
    for equation, failure, error in zip(equations, result.affine_failures, result.operator_errors, strict=True):
        _check_classification(equation, symbols, failure, error)


def _check_classification(
    equation: Tree, symbols: frozenset[str], failure: AffineFailure | None, error: tuple[str, Tree] | None
) -> None:
    if failure is not None:
        with pytest.raises(AffineAnalysisError) as reference:
            subtract_affine(as_affine(equation.left, symbols), as_affine(equation.right, symbols))
        assert str(native_affine_error(failure, tuple(symbols))) == str(reference.value)
    else:
        subtract_affine(as_affine(equation.left, symbols), as_affine(equation.right, symbols))

    def validate() -> None:
        _reference_validate(equation.left, symbols)
        _reference_validate(equation.right, symbols)

    if error is None:
        validate()
        validate_linear_operators((equation.left, equation.right), symbols)
    else:
        kind, source = error
        expected = (
            "Linear unknown selections require a literal position or coordinate."
            if kind == "selection"
            else f"Unsupported unknown-dependent linear operator: {source!s}."
        )
        with pytest.raises(AffineAnalysisError) as reference:
            validate()
        assert expected == str(reference.value)
        with pytest.raises(AffineAnalysisError) as standalone:
            validate_linear_operators((equation.left, equation.right), symbols)
        assert str(standalone.value) == expected


def test_indeterminate_affine_row_is_not_reported_as_unsupported() -> None:
    x = symbol_tree("x")
    # The deliberately malformed NEG is outside native affine construction;
    # the tensor rejection must not take precedence when replay is needed.
    first = equality_tree(Tree(ops.NEG, (x, int_tree(0))), int_tree(1))
    second = equality_tree(Tree(ops.SUM, (x, named_axis_tree(axis("fallback_axis")))), int_tree(2))
    result = NativeEquationForest.from_equations((first, second)).classify(("x",))
    assert result is not None
    assert result.affine is None
    assert result.affine_failures == (("fallback", first), ("unsupported", second.left))
    assert result.operator_errors == (None, None)
    assert result.reordered((1, 0, 1)).affine_failures == (
        ("unsupported", second.left),
        ("fallback", first),
        ("unsupported", second.left),
    )


# Historical implementation retained only as a differential test oracle.
def _depends(tree: Tree, symbols: frozenset[str]) -> bool:
    return (tree.is_leaf and tree.head.atom_type is ops.SymbolType and tree.head.value in symbols) or any(
        _depends(child, symbols) for child in tree.args
    )


def _reference_validate(tree: Tree, symbols: frozenset[str]) -> None:
    if not _depends(tree, symbols) or tree.is_leaf:
        return
    if tree.head in (ops.ADD, ops.NEG):
        for child in tree.args:
            _reference_validate(child, symbols)
        return
    if tree.head is ops.MUL:
        dependent = [child for child in tree.args if _depends(child, symbols)]
        if len(dependent) == 1:
            _reference_validate(dependent[0], symbols)
            return
    if tree.head in (ops.SUM, ops.MEAN, ops.ISEL, ops.SEL, ops.GROUP_SUM) and not any(
        _depends(child, symbols) for child in tree.args[1:]
    ):
        _validate_selection(tree)
        _reference_validate(tree.args[0], symbols)
        return
    message = f"Unsupported unknown-dependent linear operator: {tree!s}."
    raise AffineAnalysisError(message)


def _validate_selection(tree: Tree) -> None:
    if tree.head not in (ops.ISEL, ops.SEL):
        return
    selector = tree.args[-1]
    selector_type = ops.IntType if tree.head is ops.ISEL else ops.CoordinateType
    if not selector.is_leaf or selector.head.atom_type is not selector_type:
        message = "Linear unknown selections require a literal position or coordinate."
        raise AffineAnalysisError(message)


def test_standalone_tensor_validation_preserves_opaque_symbol_and_integer_types() -> None:
    class CustomInt(int):
        __slots__ = ()

    class CustomSymbol(str):
        __slots__ = ()

    x = Tree(ops.Atom(ops.SymbolType, CustomSymbol("opaque_operator_unknown")))
    position = Tree(ops.Atom(ops.IntType, CustomInt(123_456_789)))
    axis_leaf = named_axis_tree(axis("native_opaque_axis"))
    selection = Tree(ops.ISEL, (x, axis_leaf, position))
    product = Tree(ops.MUL, (x, x))
    symbols = frozenset({"opaque_operator_unknown"})
    graph = NativeExpressionGraph.from_trees((selection, product))
    assert graph.operator_errors(symbols) == (None, ("unsupported", product))
    validate_linear_operators((selection,), symbols)
    with pytest.raises(AffineAnalysisError, match="Unsupported unknown-dependent linear operator"):
        validate_linear_operators((product,), symbols)
    # Affine coefficient construction still requests replay for opaque payloads.
    forest = NativeEquationForest.from_equations((equality_tree(selection, int_tree(0)),))
    assert forest.classify(tuple(symbols)) is None
    assert forest.operator_errors(tuple(symbols)) == (None,)


def test_standalone_tensor_validation_handles_deep_shared_graph() -> None:
    x = symbol_tree("deep_operator_unknown")
    tree = x
    for _ in range(2_000):
        tree = Tree(ops.ADD, (tree, tree))
    validate_linear_operators((tree,), frozenset({"deep_operator_unknown"}))


def test_raw_operator_query_rejects_invalid_indices_and_rows() -> None:
    dag = NativeDag([("symbol", "x")], [(0, [])], [0])
    with pytest.raises(IndexError, match="Atom index"):
        dag.operator_errors([1], [0], equalities=False)
    with pytest.raises(IndexError, match="Expression index"):
        dag.operator_errors([0], [1], equalities=False)
    with pytest.raises(ValueError, match="binary equalities"):
        dag.operator_errors([0], [0], equalities=True)
    assert dag.operator_errors([0], [0], equalities=False) == [None]


def test_projected_forest_rechecks_payload_support_for_selected_rows() -> None:
    class CustomInt(int):
        __slots__ = ()

    x, y = (symbol_tree(name) for name in ("projected_payload_x", "projected_payload_y"))
    valid = equality_tree(x, int_tree(5))
    opaque = equality_tree(y, Tree(ops.Atom(ops.IntType, CustomInt(987_654_322))))
    original = NativeEquationForest.from_equations((opaque, valid))
    assert original.classify(("projected_payload_x",)) is None
    compact = original.project_rows((1,))
    expected = NativeEquationForest.from_equations((valid,)).classify(("projected_payload_x",))
    assert expected is not None
    assert compact.classify(("projected_payload_x",)) == expected
    extended = compact.extend_equations((valid, opaque))
    assert extended.classify(("projected_payload_x",)) is None
    assert compact.classify(("projected_payload_x",)) == expected
