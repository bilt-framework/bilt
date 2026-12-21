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
from bilt.symbolic._expressions import Expr
from bilt.symbolic._isolation._errors import BiltTargetNotFoundError, BiltUnsupportedIsolationError
from bilt.symbolic._isolation._rules import isolate_by_inverse_rules
from bilt.symbolic._isolation._types import (
    IsolatedTree,
    IsolationPlan,
    OccurrenceProfile,
    PlannedTree,
    SimplifiedTree,
)
from bilt.symbolic._tree import Tree
from bilt.symbolic._walk import contains, count_occurrences, subtrees


def isolate(equation: Tree, target: Expr) -> IsolatedTree:
    """Return ``equation`` with ``target`` isolated on the left."""
    if len(equation.args) != BINARY_ARG_COUNT:
        return _isolate_reference(equation, target)

    lhs, rhs = equation.args
    if target.rep.is_leaf and (lhs is target.rep or rhs is target.rep):
        # Already isolated: retain the original guard and simplifier, but avoid
        # dispatch profiling and a native import for a no-op inversion.
        return _isolate_reference(equation, target)

    # Select the single-occurrence path before normalisation. For a symbolic
    # leaf, the existing simplifier preserves occurrence counts, so repeated
    # targets can go directly to affine isolation without a second import.
    profile = _tree_occurrence_profile(equation, target)
    if profile.total_count == 1:
        native = _isolate_inverse_native(equation, target, profile)
        if native is not None:
            return native

    # Atypical compound targets still require the reference
    # post-simplification profile.
    leaf_profile = profile if target.rep.is_leaf and target.rep.head.atom_type is SymbolType else None
    return _isolate_reference(equation, target, profile=leaf_profile)


def _isolate_reference(equation: Tree, target: Expr, *, profile: OccurrenceProfile | None = None) -> IsolatedTree:
    """Original isolation preflight and inverse rules for fallback and benchmarks."""
    if any(node.head in (CONDITIONAL, WHERE) and contains(node, target.rep) for node in subtrees(equation)):
        msg = f"Cannot isolate {target!r} through a conditional or masked selection."
        raise BiltUnsupportedIsolationError(msg)
    simplified = simplify_tree(equation)
    if profile is None:
        profile = occurrence_profile(simplified, target)

    if profile.target_missing:
        message = f"Target {target!r} does not occur in equation tree."
        raise BiltTargetNotFoundError(message)

    if profile.total_count == 1:
        isolated = _isolate_single_occurrence_reference(
            simplified,
            target,
            profile,
        )
    else:
        isolated = _isolate_affine(
            simplified,
            target,
        )

    return IsolatedTree(
        relation_head=isolated.relation_head,
        target=isolated.target,
        rhs=simplify(isolated.rhs),
    )


def simplify_tree(tree: Tree) -> SimplifiedTree:
    assert_binary_relation_tree(tree)

    lhs = simplify(Expr(tree.args[0]))
    rhs = simplify(Expr(tree.args[1]))

    return SimplifiedTree(
        Tree(
            tree.head,
            (lhs.rep, rhs.rep),
        )
    )


def occurrence_profile(
    simplified: SimplifiedTree,
    target: Expr,
) -> OccurrenceProfile:
    return _tree_occurrence_profile(simplified.tree, target)


def _tree_occurrence_profile(tree: Tree, target: Expr) -> OccurrenceProfile:
    return OccurrenceProfile(
        lhs_count=count_occurrences(
            tree.args[0],
            target.rep,
        ),
        rhs_count=count_occurrences(
            tree.args[1],
            target.rep,
        ),
    )


def _isolate_inverse_native(tree: Tree, target: Expr, profile: OccurrenceProfile) -> IsolatedTree | None:
    from bilt.symbolic._native_ir import NativeEquationForest  # noqa: PLC0415 - lazy native compiler import

    result = NativeEquationForest.from_equations((tree,)).isolate_inverse(target.rep, swap_sides=profile.rhs_count > 0)
    if result is None:
        return None
    expression, verdict = result
    if verdict == "masked":
        message = f"Cannot isolate {target!r} through a conditional or masked selection."
        raise BiltUnsupportedIsolationError(message)
    if verdict == "unsupported":
        message = f"Cannot isolate {target!r} from {Expr(expression)!r}."
        raise BiltUnsupportedIsolationError(message)
    if verdict != "isolated":
        message = f"Unexpected native inverse isolation verdict: {verdict!r}."
        raise RuntimeError(message)
    return IsolatedTree(relation_head=tree.head, target=target, rhs=Expr(expression))


def _isolate_single_occurrence_reference(
    simplified: SimplifiedTree,
    target: Expr,
    profile: OccurrenceProfile,
) -> IsolatedTree:
    """Reference inverse rules for indeterminate native queries and tests."""
    planned = PlannedTree(
        simplified_tree=simplified,
        target=target,
        profile=profile,
        plan=IsolationPlan(
            swap_sides=profile.rhs_count > 0,
        ),
    )

    return isolate_by_inverse_rules(planned)


def _affine_symbol(target: Expr) -> str:
    if not (target.rep.is_leaf and target.rep.head.atom_type is SymbolType):
        message = f"Affine isolation requires a symbolic target, got {target!r}."
        raise BiltUnsupportedIsolationError(message)
    return str(target.rep.head.value)


def _isolate_affine(simplified: SimplifiedTree, target: Expr) -> IsolatedTree:
    """Use the native equation compiler for the repeated-target affine case."""
    from bilt.symbolic._native_ir import NativeEquationForest  # noqa: PLC0415 - lazy native compiler import

    symbol = _affine_symbol(target)
    tree = simplified.tree
    isolated = NativeEquationForest.from_equations((tree,)).isolate_affine(symbol)
    if isolated is None:
        return _isolate_affine_reference(simplified, target)
    if isinstance(isolated, Tree):
        return IsolatedTree(relation_head=tree.head, target=target, rhs=Expr(isolated))
    if isolated[0] == "cancelled":
        message = f"Target {target!r} cancels from the equation."
        raise BiltUnsupportedIsolationError(message)
    message = f"Target {target!r} occurs more than once and the equation is not affine in the target."
    raise BiltUnsupportedIsolationError(message) from native_affine_error(isolated, (symbol,))


def _isolate_affine_reference(simplified: SimplifiedTree, target: Expr) -> IsolatedTree:
    """Reference arithmetic for indeterminate native cases and differential tests."""
    tree = simplified.tree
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
