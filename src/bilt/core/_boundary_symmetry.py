"""Verify boundary-value and coordinate-exchange properties of scalar expressions."""

from typing import TYPE_CHECKING

from bilt.core._mathematical_properties import BoundaryValue
from bilt.core._symbolic_boundary import substitute_symbols, symbol_names
from bilt.symbolic._algebra._boundary_values import compare_boundary_value
from bilt.symbolic._algebra._equivalence import PolynomialComparison, compare_polynomial_expressions
from bilt.symbolic._tree import symbol_tree

if TYPE_CHECKING:
    from bilt.core._mathematical_properties import Symmetry
    from bilt.symbolic._tree import Tree


def verify_boundary_or_symmetry(
    expression: Tree, property_: BoundaryValue[str] | Symmetry[str]
) -> PolynomialComparison:
    """Check a property of the already expanded, dimension-checked quantity.

    Coordinates not being fixed or exchanged must be explicitly held constant.
    The caller establishes independence, coherent units, physical applicability
    and admissibility of the boundary or exchanged coordinates. In particular,
    exchanged coordinates must have compatible dimensions and domains.
    A formal difference is not itself a physical counterexample.
    """
    coordinates = (
        tuple(name for name, _ in property_.at) if isinstance(property_, BoundaryValue) else property_.exchange
    )
    independent = (*coordinates, *property_.held_constant)
    if not coordinates or len(set(independent)) != len(independent) or property_.quantity in independent:
        msg = "Boundary and symmetry checks require distinct dependent and independent roles."
        raise ValueError(msg)
    if not symbol_names(expression) <= set(independent):
        return PolynomialComparison("unknown", None, "Expression has unresolved independent coordinates.")
    if isinstance(property_, BoundaryValue):
        return compare_boundary_value(expression, dict(property_.at), property_.equals)
    first, second = property_.exchange
    exchanged = substitute_symbols(expression, {first: symbol_tree(second), second: symbol_tree(first)})
    return compare_polynomial_expressions(expression, exchanged)
