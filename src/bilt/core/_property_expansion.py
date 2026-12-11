"""Shared conservative scalar polynomial expansion for property verifiers."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from bilt.core._equation import BasicEquation
from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import FullIncidenceGraph
from bilt.core._symbolic_boundary import BoundaryResolver
from bilt.symbolic._algebra._polynomial import PolynomialAnalysisError, as_polynomial
from bilt.symbolic._differential import has_deferred_gradient
from bilt.symbolic._tree import symbol_tree

if TYPE_CHECKING:
    from bilt.core._system._implementation import Implementation
    from bilt.symbolic._tree import Tree


@dataclass(frozen=True, slots=True)
class PropertyExpansion:
    """One expanded quantity and its defining source equations."""

    quantity: str
    expression: Tree
    source_equations: frozenset[str]


def _source_is_polynomial(equation: BasicEquation, output: str) -> bool:
    """Require a constant nonzero coefficient of the isolated unknown."""
    tree = equation.__bilt_equation_tree__
    left = as_polynomial(tree.left)
    right = as_polynomial(tree.right)
    terms = set(left.coefficients) | set(right.coefficients)
    return left.coefficients.get((output,), 0) != right.coefficients.get((output,), 0) and all(
        output not in term or term == (output,) or left.coefficients.get(term, 0) == right.coefficients.get(term, 0)
        for term in terms
    )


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
    if implementation._gradient_equation_names:  # noqa: SLF001
        msg = "Independent property verification does not yet support gradient-derived equations."
        raise PolynomialAnalysisError(msg)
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
        if not isinstance(equation, BasicEquation) or not _source_is_polynomial(equation, output):
            msg = f"Source for {output!r} is not a constant-coefficient polynomial isolation."
            raise PolynomialAnalysisError(msg)
    for item in expanded:
        as_polynomial(item.expression)
    return expanded
