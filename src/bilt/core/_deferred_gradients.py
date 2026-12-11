"""Resolve fixed or request-bounded scalar model derivatives before ordinary planning."""

import typing

from bilt._backend._python import PYTHON_BACKEND
from bilt.core._equation import BasicEquation
from bilt.core._errors import BiltAnalysisError, BiltDefinitionError
from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import FullIncidenceGraph
from bilt.core._structural_analysis._causalization_block_solver._matching import build_matching_graph, find_matching
from bilt.core._structural_analysis._causalization_block_solver._planning import plan_blocks
from bilt.core._structural_analysis._causalization_block_solver._structural_validation import validate_request_structure
from bilt.symbolic._atoms import SymbolType
from bilt.symbolic._differential import DEFERRED_GRAD, has_automatic_gradient, has_deferred_gradient
from bilt.symbolic._differentiation import jvp_tree
from bilt.symbolic._errors import BiltSymbolicError
from bilt.symbolic._expressions import Expr, TensorExpr
from bilt.symbolic._isolation._errors import BiltIsolationError
from bilt.symbolic._isolation._isolate import isolate
from bilt.symbolic._tree import Tree, int_tree, symbol_tree
from bilt.symbolic._walk import subtrees

if typing.TYPE_CHECKING:
    import collections.abc

    from bilt.core._model_constituent import BiltModelConstituent


def _name(tree: Tree) -> str:
    return typing.cast("str", tree.head.value)


def _symbols(tree: Tree) -> set[str]:
    return {_name(node) for node in subtrees(tree) if node.head.atom_type is SymbolType}


def _substitute(tree: Tree, expressions: collections.abc.Mapping[str, Tree]) -> Tree:
    """Substitute simultaneously, retaining shared immutable subtrees."""
    cache: dict[Tree, Tree] = {}

    def visit(node: Tree) -> Tree:
        if node in cache:
            return cache[node]
        if node.head.atom_type is SymbolType:
            result = expressions.get(_name(node), node)
        elif node.is_leaf:
            result = node
        else:
            result = Tree(node.head, tuple(visit(child) for child in node.args))
        cache[node] = result
        return result

    return visit(tree)


class _BoundaryResolver:
    """Use the existing structural validator and matching for a fixed symbolic boundary."""

    def __init__(self, incidence: FullIncidenceGraph, boundary: set[str]) -> None:
        self.incidence = incidence
        self.boundary = boundary
        self.assignments = find_matching(build_matching_graph(incidence, boundary))
        self.expanded = {name: symbol_tree(name) for name in boundary}

    def expand(self, tree: Tree) -> Tree:
        for target in sorted(_symbols(tree) - self.boundary):
            self._expand_target(target)
        return _substitute(tree, self.expanded)

    def _expand_target(self, target: str) -> None:
        if target in self.expanded:
            return
        if target not in self.incidence.attribute_nodes:
            msg = f"No ordinary equation defines {target!r} from the independent boundary."
            raise BiltDefinitionError(msg)
        validate_request_structure(self.incidence, self.boundary, target)
        blocks = plan_blocks(self.assignments, self.boundary, target, backend=PYTHON_BACKEND)
        for block in blocks:
            if block.is_cyclic:
                msg = "Deferred gradient resolution does not support coupled equation blocks."
                raise BiltDefinitionError(msg)
            step = block.steps[0]
            equation = step.operation
            if not isinstance(equation, BasicEquation) or not equation.__bilt_equation_tree__.is_equality:
                msg = "Deferred gradient resolution requires ordinary scalar equalities."
                raise BiltDefinitionError(msg)
            if any(isinstance(symbol, TensorExpr) for symbol in equation.__bilt_equation_symbols__.values()):
                msg = "Deferred gradient resolution does not support explicit tensor equations."
                raise BiltDefinitionError(msg)
            rhs = isolate(equation.__bilt_equation_tree__, Expr.symbol(step.output)).rhs.tree
            if not _symbols(rhs) <= self.expanded.keys():
                msg = f"Unresolved dependencies while expanding {step.output!r}."
                raise BiltDefinitionError(msg)
            self.expanded[step.output] = _substitute(rhs, self.expanded)


def _resolve_tree(tree: Tree, incidence: FullIncidenceGraph, inputs: frozenset[str] | None) -> Tree:
    cache: dict[Tree, Tree] = {}
    resolvers: dict[frozenset[str], _BoundaryResolver] = {}

    def visit(node: Tree) -> Tree:
        if node in cache:
            return cache[node]
        if node.head is DEFERRED_GRAD:
            expression, selector, *independent = node.args
            boundary = frozenset(map(_name, independent)) if independent else inputs
            if boundary is None or _name(selector) not in boundary:
                msg = f"Gradient selector {_name(selector)!r} must be a supplied independent input or explicitly declared."
                raise BiltDefinitionError(msg)
            resolver = resolvers.get(boundary)
            if resolver is None:
                resolver = _BoundaryResolver(incidence, set(boundary))
                resolvers[boundary] = resolver
            result = jvp_tree(resolver.expand(visit(expression)), {_name(selector): int_tree(1)})
        elif node.is_leaf:
            result = node
        else:
            result = Tree(node.head, tuple(visit(child) for child in node.args))
        cache[node] = result
        return result

    return visit(tree)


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
