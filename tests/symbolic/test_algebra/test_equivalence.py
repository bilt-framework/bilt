"""Exact expression comparison does not confuse unsupported with unequal."""

from fractions import Fraction

import pytest

from bilt.symbolic._algebra._equivalence import compare_polynomial_expressions
from bilt.symbolic._expressions import Expr


def test_equivalent_expanded_and_factored_expressions() -> None:
    x, y = Expr.symbol("x"), Expr.symbol("y")
    result = compare_polynomial_expressions(((x + y) ** 2).tree, (x**2 + 2 * x * y + y**2).tree)
    assert result.status == "identical"
    assert result.residual is not None
    assert result.residual.is_zero


def test_difference_retains_exact_nonzero_residual() -> None:
    m, v = Expr.symbol("m"), Expr.symbol("v")
    result = compare_polynomial_expressions((2 * m * v).tree, (m * v).tree)
    assert result.status == "different"
    assert result.residual is not None
    assert result.residual.coefficients == {("m", "v"): Fraction(1)}


def test_unsupported_relation_remains_unknown() -> None:
    x = Expr.symbol("x")
    tree = (1 / x).tree
    result = compare_polynomial_expressions(tree, tree)
    assert result.status == "unknown"
    assert result.residual is None
    assert result.reason


def test_budget_exhaustion_is_not_a_negative_result() -> None:
    x, y = Expr.symbol("x"), Expr.symbol("y")
    result = compare_polynomial_expressions(x.tree, y.tree, max_terms=1)
    assert result.status == "unknown"
    assert result.residual is None
    with pytest.raises(ValueError, match="nonnegative"):
        compare_polynomial_expressions(x.tree, y.tree, max_degree=-1)
