"""Local symbolic partial derivatives usable in equation definitions."""

import typing

from bilt._preview import require_preview
from bilt.core._equation_tracing import is_tracing_equation
from bilt.symbolic._atoms import SymbolType
from bilt.symbolic._differential import DEFERRED_GRAD, has_deferred_gradient
from bilt.symbolic._differentiation import jvp_tree
from bilt.symbolic._expressions import Expr, TensorExpr, as_tree
from bilt.symbolic._tree import Tree, int_tree, symbol_tree

__all__ = ["grad", "hessian", "jacobian"]


def _symbol_name(selector: object) -> str:
    if not isinstance(selector, Expr) or isinstance(selector, TensorExpr) or not selector.is_symbol:
        msg = "wrt must refer to a symbolic equation parameter, not a numerical value or expression."
        raise TypeError(msg)
    if selector.tree.head.atom_type is not SymbolType:
        msg = "wrt must be a symbolic equation parameter."
        raise TypeError(msg)
    return typing.cast("str", selector.tree.head.value)


def _selectors(selectors: tuple[object, ...]) -> tuple[str, ...]:
    if not isinstance(selectors, tuple) or not selectors:
        msg = "wrt must be a tuple containing at least one symbolic equation parameter."
        raise ValueError(msg)
    names = tuple(_symbol_name(selector) for selector in selectors)
    if len(names) != len(set(names)):
        msg = "wrt contains duplicate equation parameters."
        raise ValueError(msg)
    return names


def _expression_tree(expression: object) -> Tree:
    if isinstance(expression, TensorExpr):
        msg = "Explicit tensor expressions are not supported by preview symbolic differentiation."
        raise TypeError(msg)
    return as_tree(expression)


def _partial(expression: Tree, parameter: str) -> Tree:
    return jvp_tree(expression, {parameter: int_tree(1)})


@typing.overload
def grad(
    expression: object, *, wrt: tuple[object, ...], independent: tuple[object, ...] | None = None, preview: bool = False
) -> tuple[Expr, ...]: ...


@typing.overload
def grad(
    expression: object, *, wrt: object, independent: tuple[object, ...] | None = None, preview: bool = False
) -> Expr: ...


def grad(
    expression: object, *, wrt: object, independent: tuple[object, ...] | None = None, preview: bool = False
) -> Expr | tuple[Expr, ...]:
    """Differentiate a local symbolic expression with respect to equation parameters.

    A scalar selector returns an expression; a tuple returns an ordered tuple.
    In equations, infer the independent boundary from supplied model inputs
    unless independent is explicitly specified. Outside tracing, omitted
    independent means local symbolic differentiation.
    In an ODE region, a matching at(state, wrt=coordinate, ...) condition
    identifies an automatic grad(state, wrt=coordinate) as a formal rate.
    Explicit preview opt-in is required.
    """
    require_preview("symbolic_differentiation", enabled=preview)
    tree = _expression_tree(expression)
    names = _selectors(wrt) if isinstance(wrt, tuple) else (_symbol_name(wrt),)
    if independent is None:
        derivatives = (
            tuple(Expr(Tree(DEFERRED_GRAD, (tree, symbol_tree(name)))) for name in names)
            if is_tracing_equation()
            else tuple(Expr(_partial(tree, name)) for name in names)
        )
    else:
        boundary = _selectors(independent)
        if not set(names) <= set(boundary):
            msg = "independent must include every wrt selector."
            raise ValueError(msg)
        if has_deferred_gradient(tree):
            msg = "Nested deferred gradients are not supported yet."
            raise ValueError(msg)
        boundary_trees = tuple(symbol_tree(name) for name in boundary)
        derivatives = tuple(Expr(Tree(DEFERRED_GRAD, (tree, symbol_tree(name), *boundary_trees))) for name in names)
    return derivatives if isinstance(wrt, tuple) else derivatives[0]


def jacobian(
    expressions: tuple[object, ...], *, wrt: tuple[object, ...], preview: bool = False
) -> tuple[tuple[Expr, ...], ...]:
    """Return local symbolic partial derivatives (output rows, input columns)."""
    require_preview("symbolic_differentiation", enabled=preview)
    if not isinstance(expressions, tuple) or not expressions:
        msg = "jacobian requires a non-empty tuple of output expressions."
        raise ValueError(msg)
    names = _selectors(wrt)
    trees = tuple(_expression_tree(expression) for expression in expressions)
    return tuple(tuple(Expr(_partial(tree, name)) for name in names) for tree in trees)


def hessian(expression: object, *, wrt: tuple[object, ...], preview: bool = False) -> tuple[tuple[Expr, ...], ...]:
    """Return a Hessian using two formal symbolic differentiation passes."""
    require_preview("symbolic_differentiation", enabled=preview)
    names = _selectors(wrt)
    tree = _expression_tree(expression)
    first = tuple(_partial(tree, name) for name in names)
    return tuple(tuple(Expr(_partial(derivative, name)) for name in names) for derivative in first)
