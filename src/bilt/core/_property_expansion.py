"""Shared conservative scalar polynomial expansion for property verifiers."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from bilt.core._equation import BasicEquation
from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import FullIncidenceGraph
from bilt.core._symbolic_boundary import BoundaryResolver, substitute_symbols, symbol_names
from bilt.symbolic._algebra._equivalence import compare_polynomial_expressions
from bilt.symbolic._algebra._polynomial import PolynomialAnalysisError, as_polynomial
from bilt.symbolic._differential import has_deferred_gradient
from bilt.symbolic._tree import symbol_tree

if TYPE_CHECKING:
    from bilt.core._deferred_gradients import GradientDerivation
    from bilt.core._system._implementation import Implementation
    from bilt.symbolic._tree import Tree


@dataclass(frozen=True, slots=True)
class PropertyExpansion:
    """One expanded quantity and its defining source equations."""

    quantity: str
    expression: Tree
    source_equations: frozenset[str]


def _source_is_polynomial(tree: Tree, output: str) -> bool:
    """Require a constant nonzero coefficient of the isolated unknown."""
    left = as_polynomial(tree.left)
    right = as_polynomial(tree.right)
    terms = set(left.coefficients) | set(right.coefficients)
    return left.coefficients.get((output,), 0) != right.coefficients.get((output,), 0) and all(
        output not in term or term == (output,) or left.coefficients.get(term, 0) == right.coefficients.get(term, 0)
        for term in terms
    )


def _certify_gradient(derivation: GradientDerivation) -> None:
    """Replay original constant-coefficient sources before trusting a resolved gradient."""
    expression = derivation.gradient.args[0]
    substitutions = dict(derivation.substitutions)
    as_polynomial(expression)
    as_polynomial(derivation.expanded_expression)
    as_polynomial(derivation.derivative)
    if {name for _, name, _ in derivation.isolations} != derivation.source_equations:
        msg = "Incomplete gradient source provenance."
        raise PolynomialAnalysisError(msg)
    for output, name, tree in derivation.isolations:
        if not _source_is_polynomial(tree, output):
            msg = f"Gradient source {name!r} is not a constant-coefficient polynomial isolation."
            raise PolynomialAnalysisError(msg)
        comparison = compare_polynomial_expressions(
            substitute_symbols(tree.left, substitutions), substitute_symbols(tree.right, substitutions)
        )
        if comparison.status != "identical":
            msg = f"Cannot certify gradient source isolation {name!r}."
            raise PolynomialAnalysisError(msg)
    if (
        not symbol_names(derivation.expanded_expression) <= derivation.independent
        or compare_polynomial_expressions(
            substitute_symbols(expression, substitutions), derivation.expanded_expression
        ).status
        != "identical"
    ):
        msg = "Cannot certify the expanded gradient expression."
        raise PolynomialAnalysisError(msg)
    # Independently compare the rational coefficients of the first derivative.
    coefficients = as_polynomial(derivation.expanded_expression).coefficients
    expected = {}
    for term, coefficient in coefficients.items():
        power = term.count(derivation.wrt)
        if power:
            reduced = list(term)
            reduced.remove(derivation.wrt)
            expected[tuple(reduced)] = coefficient * power
    if as_polynomial(derivation.derivative).coefficients != expected:
        msg = "Cannot certify resolved gradient coefficients."
        raise PolynomialAnalysisError(msg)


def require_certified_gradient_sources(implementation: Implementation, sources: frozenset[str]) -> None:
    """Certify only derivative evidence used by the requested check."""
    for name in sorted(sources):
        for derivation in implementation._gradient_derivations.get(name, ()):  # noqa: SLF001
            _certify_gradient(derivation)


def expand_property_quantities(
    implementation: Implementation, quantities: tuple[str, ...], boundary: frozenset[str]
) -> tuple[PropertyExpansion, ...]:
    """Expand on an explicit scalar boundary using constant-coefficient isolation.

    The caller establishes physical applicability and boundary admissibility.
    Original and expanded expressions must be supported polynomials. A
    variable coefficient cannot be cancelled to manufacture a global proof.
    """
    if not (set(quantities) | boundary) <= implementation.system.__bilt_port_declarations__.keys():
        msg = "Property expansion requires declared interface quantities."
        raise ValueError(msg)
    components = implementation._components  # noqa: SLF001
    declarations = implementation._port_declarations  # noqa: SLF001
    if any(
        not isinstance(component, BasicEquation)
        or component.__bilt_sub_systems__
        or not component.__bilt_equation_tree__.is_equality
        or has_deferred_gradient(component.__bilt_equation_tree__)
        for component in components.values()
    ) or any(declaration.absolute or declaration.over_a_domain for declaration in declarations.values()):
        msg = "Property expansion requires local relative scalar-compatible equalities."
        raise PolynomialAnalysisError(msg)

    resolver = BoundaryResolver(FullIncidenceGraph(components.values()), set(boundary))
    expanded = tuple(
        PropertyExpansion(quantity, *resolver.expand_with_sources(symbol_tree(quantity))) for quantity in quantities
    )
    for output in resolver.expanded.keys() - boundary:
        equation = resolver.assignments[output]
        if not isinstance(equation, BasicEquation) or not _source_is_polynomial(
            equation.__bilt_equation_tree__, output
        ):
            msg = f"Source for {output!r} is not a constant-coefficient polynomial isolation."
            raise PolynomialAnalysisError(msg)
    require_certified_gradient_sources(
        implementation, frozenset(name for item in expanded for name in item.source_equations)
    )
    for item in expanded:
        as_polynomial(item.expression)
    return expanded
