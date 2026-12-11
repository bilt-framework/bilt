"""Verify a bound scalar differential identity without adding model constraints."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from bilt._base_error import BiltError
from bilt.core._property_expansion import expand_property_quantities
from bilt.symbolic._algebra._equivalence import PolynomialComparison, compare_polynomial_expressions
from bilt.symbolic._algebra._polynomial import PolynomialAnalysisError
from bilt.symbolic._differentiation import jvp_tree
from bilt.symbolic._tree import int_tree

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
    expression, expected = expand_property_quantities(implementation, (identity.quantity, identity.equals), boundary)
    derivative = jvp_tree(expression.expression, {identity.wrt: int_tree(1)})
    comparison = compare_polynomial_expressions(derivative, expected.expression)
    return DifferentialVerification(
        comparison, boundary, expression.source_equations | expected.source_equations, derivative
    )
