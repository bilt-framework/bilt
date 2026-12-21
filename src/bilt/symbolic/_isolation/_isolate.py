__all__ = ["isolate"]


from bilt.symbolic._algebra._affine import (
    AffineAnalysisError,
    as_affine,
    native_affine_error,
    subtract_affine,
)
from bilt.symbolic._algebra._expr_ops import (
    BINARY_ARG_COUNT,
    assert_binary_relation_tree,
    divide,
    is_zero,
    negate,
    simplify,
    zero,
)
from bilt.symbolic._atoms import CONDITIONAL, WHERE, SymbolType
from bilt.symbolic._compiler_session import equation_forest
from bilt.symbolic._expressions import Expr
from bilt.symbolic._isolation._errors import BiltTargetNotFoundError, BiltUnsupportedIsolationError
from bilt.symbolic._isolation._rules import isolate_expr_by_inverse_rules
from bilt.symbolic._isolation._types import IsolatedTree
from bilt.symbolic._tree import Tree
from bilt.symbolic._walk import contains, count_occurrences, subtrees


def isolate(equation: Tree, target: Expr) -> IsolatedTree:
    """Return ``equation`` with ``target`` isolated on the left."""
    if len(equation.args) != BINARY_ARG_COUNT:
        return _isolate_reference(equation, target)

    lhs, rhs = equation.args
    if target.rep.is_leaf and target.rep.head.atom_type is SymbolType and equation.head not in (CONDITIONAL, WHERE):
        # An already isolated leaf does not need an imported graph. Check
        # the other side for repeated targets before taking the fast path.
        other = rhs if lhs is target.rep else lhs if rhs is target.rep else None
        if other is not None and not contains(other, target.rep):
            return IsolatedTree(relation_head=equation.head, target=target, rhs=simplify(Expr(other)))

    result = equation_forest(equation).isolate_scalar(target.rep)
    if result is None:
        return _isolate_reference(equation, target)
    return _decode_isolation(equation, target, *result)


def _decode_isolation(equation: Tree, target: Expr, expression: Tree, verdict: str) -> IsolatedTree:
    if verdict == "isolated":
        return IsolatedTree(relation_head=equation.head, target=target, rhs=Expr(expression))
    if verdict == "missing":
        message = f"Target {target!r} does not occur in equation tree."
        raise BiltTargetNotFoundError(message)
    if verdict == "masked":
        message = f"Cannot isolate {target!r} through a conditional or masked selection."
        raise BiltUnsupportedIsolationError(message)
    if verdict == "inverse_unsupported":
        message = f"Cannot isolate {target!r} from {Expr(expression)!r}."
        raise BiltUnsupportedIsolationError(message)
    if verdict == "requires_symbol":
        message = f"Affine isolation requires a symbolic target, got {target!r}."
        raise BiltUnsupportedIsolationError(message)
    if verdict == "cancelled":
        message = f"Target {target!r} cancels from the equation."
        raise BiltUnsupportedIsolationError(message)
    if verdict in ("affine_nonlinear", "affine_unsupported"):
        message = f"Target {target!r} occurs more than once and the equation is not affine in the target."
        failure = (verdict.removeprefix("affine_"), expression)
        raise BiltUnsupportedIsolationError(message) from native_affine_error(failure, (_affine_symbol(target),))
    message = f"Unexpected native scalar isolation verdict: {verdict!r}."
    raise RuntimeError(message)


def _isolate_reference(equation: Tree, target: Expr) -> IsolatedTree:
    """Independent Python fallback for indeterminate native queries and tests."""
    if any(node.head in (CONDITIONAL, WHERE) and contains(node, target.rep) for node in subtrees(equation)):
        message = f"Cannot isolate {target!r} through a conditional or masked selection."
        raise BiltUnsupportedIsolationError(message)
    assert_binary_relation_tree(equation)
    lhs, rhs = (simplify(Expr(side)) for side in equation.args)
    lhs_count = count_occurrences(lhs.rep, target.rep)
    rhs_count = count_occurrences(rhs.rep, target.rep)
    total = lhs_count + rhs_count
    if total == 0:
        message = f"Target {target!r} does not occur in equation tree."
        raise BiltTargetNotFoundError(message)
    if total == 1:
        if rhs_count:
            lhs, rhs = rhs, lhs
        isolated = isolate_expr_by_inverse_rules(lhs, rhs, target, equation.head)
    else:
        isolated = _isolate_affine_reference(Tree(equation.head, (lhs.rep, rhs.rep)), target)
    return IsolatedTree(relation_head=isolated.relation_head, target=isolated.target, rhs=simplify(isolated.rhs))


def _affine_symbol(target: Expr) -> str:
    if not (target.rep.is_leaf and target.rep.head.atom_type is SymbolType):
        message = f"Affine isolation requires a symbolic target, got {target!r}."
        raise BiltUnsupportedIsolationError(message)
    return str(target.rep.head.value)


def _isolate_affine_reference(tree: Tree, target: Expr) -> IsolatedTree:
    """Reference arithmetic for indeterminate native cases and differential tests."""
    symbol = _affine_symbol(target)
    symbols = frozenset({symbol})

    try:
        left = as_affine(
            tree.args[0],
            symbols,
        )
        right = as_affine(
            tree.args[1],
            symbols,
        )
    except AffineAnalysisError as error:
        message = f"Target {target!r} occurs more than once and the equation is not affine in the target."
        raise BiltUnsupportedIsolationError(message) from error

    form = subtract_affine(left, right)

    coefficient = form.coefficients.get(
        symbol,
        zero(),
    )

    if is_zero(coefficient):
        message = f"Target {target!r} cancels from the equation."
        raise BiltUnsupportedIsolationError(message)

    rhs = divide(
        negate(form.constant),
        coefficient,
    )

    return IsolatedTree(
        relation_head=tree.head,
        target=target,
        rhs=Expr(rhs),
    )
