"""Resolve fixed or request-bounded scalar model derivatives before ordinary planning."""

import typing

from bilt.core._equation import BasicEquation
from bilt.core._errors import BiltAnalysisError, BiltDefinitionError
from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import FullIncidenceGraph
from bilt.core._symbolic_boundary import BoundaryResolver, symbol_name, symbol_names
from bilt.symbolic._differential import DEFERRED_GRAD, has_automatic_gradient, has_deferred_gradient
from bilt.symbolic._differentiation import jvp_tree
from bilt.symbolic._errors import BiltSymbolicError
from bilt.symbolic._isolation._errors import BiltIsolationError
from bilt.symbolic._tree import Tree, int_tree
from bilt.symbolic._walk import subtrees

if typing.TYPE_CHECKING:
    import collections.abc

    from bilt.core._model_constituent import BiltModelConstituent


def _resolve_tree(tree: Tree, incidence: FullIncidenceGraph, inputs: frozenset[str] | None) -> Tree:
    cache: dict[Tree, Tree] = {}
    resolvers: dict[frozenset[str], BoundaryResolver] = {}

    def visit(node: Tree) -> Tree:
        if node in cache:
            return cache[node]
        if node.head is DEFERRED_GRAD:
            expression, selector, *independent = node.args
            boundary = frozenset(map(symbol_name, independent)) if independent else inputs
            if boundary is None or symbol_name(selector) not in boundary:
                msg = f"Gradient selector {symbol_name(selector)!r} must be a supplied independent input or explicitly declared."
                raise BiltDefinitionError(msg)
            resolver = resolvers.get(boundary)
            if resolver is None:
                resolver = BoundaryResolver(incidence, set(boundary))
                resolvers[boundary] = resolver
            result = jvp_tree(resolver.expand(visit(expression)), {symbol_name(selector): int_tree(1)})
        elif node.is_leaf:
            result = node
        else:
            result = Tree(node.head, tuple(visit(child) for child in node.args))
        cache[node] = result
        return result

    return visit(tree)


def has_model_dependent_gradient(tree: Tree) -> bool:
    """Distinguish derivatives needing model equations from explicit local formulas.

    Automatic boundaries are conservatively model-dependent. A fixed-boundary
    derivative whose expression uses only its declared independent symbols
    does not need another equation to define that expression.
    """
    for node in subtrees(tree):
        if node.head is not DEFERRED_GRAD:
            continue
        expression, _, *independent = node.args
        if not independent or not symbol_names(expression) <= frozenset(map(symbol_name, independent)):
            return True
    return False


def needs_gradient_boundary(components: collections.abc.Mapping[str, BiltModelConstituent]) -> bool:
    """Return whether an implementation must be resolved per input boundary."""
    return any(
        isinstance(component, BasicEquation) and has_automatic_gradient(component.__bilt_equation_tree__)
        for component in components.values()
    )


def resolve_deferred_gradients(
    components: collections.abc.Mapping[str, BiltModelConstituent],
    *,
    inputs: frozenset[str] | None = None,
) -> dict[str, BiltModelConstituent]:
    """Expand local scalar model derivatives and return ordinary equations.

    All derivative-bearing equations are excluded from the source relation
    set; no derivative can provide its own dependencies. The original
    equations remain simultaneous constraints in the resulting implementation.
    """
    deferred = {
        name: component
        for name, component in components.items()
        if isinstance(component, BasicEquation) and has_deferred_gradient(component.__bilt_equation_tree__)
    }
    if not deferred:
        return dict(components)

    if any(
        not isinstance(component, BasicEquation) or component.__bilt_sub_systems__ for component in components.values()
    ):
        msg = "Deferred gradient resolution currently requires an implementation of local equations only."
        raise BiltDefinitionError(msg)

    if inputs is None and needs_gradient_boundary(components):
        # Keep the original source equations, including fixed-boundary derivatives,
        # so no derivative-derived row can become a source on the later request.
        return dict(components)

    incidence = FullIncidenceGraph(component for name, component in components.items() if name not in deferred)
    declarations = {
        name: declaration
        for component in components.values()
        for name, declaration in component.__bilt_port_declarations__.items()
    }
    resolved = dict(components)
    for name, equation in deferred.items():
        try:
            tree = _resolve_tree(equation.__bilt_equation_tree__, incidence, inputs)
            resolved[name] = equation.with_resolved_tree(tree, declarations)
        except (BiltAnalysisError, BiltIsolationError, BiltSymbolicError) as error:
            msg = f"Cannot resolve deferred gradient in equation {name!r}: {error}"
            raise BiltDefinitionError(msg) from error
    return resolved
