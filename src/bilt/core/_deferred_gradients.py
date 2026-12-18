"""Resolve fixed or request-bounded scalar model derivatives before ordinary planning."""

import typing
from dataclasses import dataclass

from bilt.core._equation import BasicEquation
from bilt.core._errors import BiltAnalysisError, BiltDefinitionError
from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import FullIncidenceGraph
from bilt.core._symbolic_boundary import BoundaryResolver, symbol_name, symbol_names
from bilt.symbolic._differential import DEFERRED_GRAD, has_automatic_gradient, has_deferred_gradient
from bilt.symbolic._differentiation import jvp_tree
from bilt.symbolic._errors import BiltSymbolicError
from bilt.symbolic._isolation._errors import BiltIsolationError
from bilt.symbolic._tree import Tree, int_tree

if typing.TYPE_CHECKING:
    import collections.abc

    from bilt.core._model_constituent import BiltModelConstituent


@dataclass(frozen=True, slots=True)
class GradientDerivation:
    """Provenance of one resolved gradient, before verification certification."""

    equation: Tree
    gradient: Tree
    wrt: str
    independent: frozenset[str]
    source_equations: frozenset[str]
    expanded_expression: Tree
    derivative: Tree
    isolations: tuple[tuple[str, str, Tree], ...]
    substitutions: tuple[tuple[str, Tree], ...]


def _capture_derivation(  # noqa: PLR0913
    equation: Tree,
    node: Tree,
    resolver: BoundaryResolver,
    *,
    expanded: Tree,
    sources: frozenset[str],
    derivative: Tree,
) -> GradientDerivation:
    isolations = []
    for output in sorted(resolver.expanded.keys() - resolver.boundary):
        source = resolver.assignments[output]
        if isinstance(source, BasicEquation) and source.__bilt_name__ in sources:
            isolations.append((output, source.__bilt_name__, source.__bilt_equation_tree__))
    return GradientDerivation(
        equation,
        node,
        symbol_name(node.args[1]),
        frozenset(resolver.boundary),
        sources,
        expanded,
        derivative,
        tuple(isolations),
        tuple(sorted(resolver.expanded.items())),
    )


def _resolve_tree(
    tree: Tree,
    incidence: FullIncidenceGraph,
    inputs: frozenset[str] | None,
    derivations: list[GradientDerivation] | None = None,
    *,
    evolving: frozenset[str] | None = None,
) -> Tree:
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
            expanded, sources = resolver.expand_with_sources(visit(expression))
            if (
                evolving is not None
                and not independent
                and symbol_name(selector) not in evolving
                and symbol_names(expanded) & evolving
            ):
                msg = (
                    "A gradient of a state-dependent expression with respect to a coordinate or parameter "
                    "requires a supported differential relationship or an explicit independent boundary."
                )
                raise BiltDefinitionError(msg)
            result = jvp_tree(expanded, {symbol_name(selector): int_tree(1)})
            if derivations is not None:
                derivations.append(
                    _capture_derivation(tree, node, resolver, expanded=expanded, sources=sources, derivative=result)
                )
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
    derivations: dict[str, tuple[GradientDerivation, ...]] | None = None,
    sources: collections.abc.Iterable[BiltModelConstituent] | None = None,
    evolving: frozenset[str] | None = None,
) -> dict[str, BiltModelConstituent]:
    """Expand local scalar model derivatives and return ordinary equations.

    All derivative-bearing equations are excluded from the source relation
    set; no derivative can provide its own dependencies. The original
    equations remain simultaneous constraints in the resulting implementation.
    A differential region can restrict sources to its ordinary equations and
    specify evolving states so a total trajectory derivative is not silently
    evaluated as a partial derivative at fixed state.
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

    source_components = (
        tuple(component for name, component in components.items() if name not in deferred)
        if sources is None
        else tuple(
            component
            for component in sources
            if isinstance(component, BasicEquation) and not has_deferred_gradient(component.__bilt_equation_tree__)
        )
    )
    incidence = FullIncidenceGraph(source_components)
    declarations = {
        name: declaration
        for component in (*source_components, *components.values())
        for name, declaration in component.__bilt_port_declarations__.items()
    }
    resolved = dict(components)
    for name, equation in deferred.items():
        try:
            records: list[GradientDerivation] = []
            tree = _resolve_tree(
                equation.__bilt_equation_tree__,
                incidence,
                inputs,
                records if derivations is not None else None,
                evolving=evolving,
            )
            resolved[name] = equation.with_resolved_tree(tree, declarations)
            if derivations is not None:
                derivations[name] = tuple(records)
        except (BiltAnalysisError, BiltIsolationError, BiltSymbolicError) as error:
            msg = f"Cannot resolve deferred gradient in equation {name!r}: {error}"
            raise BiltDefinitionError(msg) from error
    return resolved
