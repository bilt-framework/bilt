"""Verify a bound scalar differential identity without adding model constraints."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from bilt._base_error import BiltError
from bilt.core._equation import BasicEquation
from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import FullIncidenceGraph
from bilt.core._symbolic_boundary import BoundaryResolver
from bilt.symbolic._algebra._equivalence import PolynomialComparison, compare_polynomial_expressions
from bilt.symbolic._algebra._polynomial import PolynomialAnalysisError, as_polynomial
from bilt.symbolic._differential import has_deferred_gradient
from bilt.symbolic._differentiation import jvp_tree
from bilt.symbolic._tree import int_tree, symbol_tree

if TYPE_CHECKING:
    from bilt.core._mathematical_properties import DifferentialIdentity
    from bilt.core._system._implementation import Implementation
    from bilt.symbolic._tree import Tree


@dataclass(frozen=True, slots=True)
class DifferentialVerification:
    """Formal comparison over an explicit independent boundary."""

    comparison: PolynomialComparison
    independent: frozenset[str]
    source_equations: frozenset[str] = frozenset()
    derivative: Tree | None = None


def _source_is_polynomial(equation: BasicEquation, output: str) -> bool:
    """Require a constant nonzero coefficient of the isolated unknown."""
    tree = equation.__bilt_equation_tree__
    left = as_polynomial(tree.left)
    right = as_polynomial(tree.right)
    terms = set(left.coefficients) | set(right.coefficients)
    return (
        left.coefficients.get((output,), 0) != right.coefficients.get((output,), 0)
        and all(
            output not in term or term == (output,) or left.coefficients.get(term, 0) == right.coefficients.get(term, 0)
            for term in terms
        )
    )


def verify_differential_identity(
    implementation: Implementation, identity: DifferentialIdentity[str]
) -> DifferentialVerification:
    """Compare the derivative with the expected quantity on the stated boundary.

    This is a bounded formal comparison, not automatic physical applicability,
    feasibility or a counterexample on a constrained domain. Only local
    relative scalar-compatible polynomial equalities with acyclic, constant
    coefficient isolation are supported. The caller establishes that the
    independent coordinates and physical assumptions are appropriate.
    """
    boundary = frozenset((identity.wrt, *identity.held_constant))
    fields = boundary | {identity.quantity, identity.equals}
    declarations = implementation.system.__bilt_port_declarations__
    if not fields <= declarations.keys():
        msg = "Differential identity requires declared interface quantities."
        raise ValueError(msg)
    if len(boundary) != 1 + len(identity.held_constant) or {identity.quantity, identity.equals} & boundary:
        msg = "Differential identity requires distinct dependent and independent roles."
        raise ValueError(msg)
    if declarations[identity.quantity].dimensionality / declarations[identity.wrt].dimensionality != (
        declarations[identity.equals].dimensionality
    ):
        msg = "Differential identity has incompatible dimensions."
        raise ValueError(msg)

    try:
        return _compare(implementation, identity, boundary)
    except (BiltError, PolynomialAnalysisError, NotImplementedError) as error:
        return DifferentialVerification(PolynomialComparison("unknown", None, str(error)), boundary)


def _compare(
    implementation: Implementation, identity: DifferentialIdentity[str], boundary: frozenset[str]
) -> DifferentialVerification:
    components = implementation._components  # noqa: SLF001
    declarations = implementation._port_declarations  # noqa: SLF001
    if any(
        not isinstance(component, BasicEquation)
        or component.__bilt_sub_systems__
        or not component.__bilt_equation_tree__.is_equality
        or has_deferred_gradient(component.__bilt_equation_tree__)
        for component in components.values()
    ) or any(declaration.absolute or declaration.over_a_domain for declaration in declarations.values()):
        msg = "Differential verification requires local relative scalar-compatible equalities."
        raise PolynomialAnalysisError(msg)

    resolver = BoundaryResolver(FullIncidenceGraph(components.values()), set(boundary))
    expression, sources = resolver.expand_with_sources(symbol_tree(identity.quantity))
    expected, expected_sources = resolver.expand_with_sources(symbol_tree(identity.equals))
    for output in resolver.expanded.keys() - boundary:
        equation = resolver.assignments[output]
        if not isinstance(equation, BasicEquation) or not _source_is_polynomial(equation, output):
            msg = f"Source for {output!r} is not a constant-coefficient polynomial isolation."
            raise PolynomialAnalysisError(msg)
    # Check definedness before differentiation can simplify away a singular term.
    as_polynomial(expression)
    as_polynomial(expected)
    derivative = jvp_tree(expression, {identity.wrt: int_tree(1)})
    comparison = compare_polynomial_expressions(derivative, expected)
    return DifferentialVerification(comparison, boundary, sources | expected_sources, derivative)
