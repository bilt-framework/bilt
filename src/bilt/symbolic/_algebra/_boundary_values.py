"""Exact partial substitution of scalar polynomial coordinates."""

from fractions import Fraction
from typing import TYPE_CHECKING

from bilt.symbolic._algebra._equivalence import PolynomialComparison
from bilt.symbolic._algebra._polynomial import Polynomial, PolynomialAnalysisError, as_polynomial

if TYPE_CHECKING:
    from collections.abc import Mapping

    from bilt.symbolic._algebra._polynomial import Monomial
    from bilt.symbolic._tree import Tree


def substitute_polynomial_values(polynomial: Polynomial, values: Mapping[str, int | Fraction]) -> Polynomial:
    """Fix selected coordinates at exact coherent magnitudes.

    Unassigned coordinates remain symbolic; repeated factors represent powers.
    Substitution cannot increase degree or the number of terms. Callers check
    coordinate dimensions, admissibility and feasibility of the boundary.
    """
    if any(not isinstance(value, (int, Fraction)) for value in values.values()):
        msg = "Boundary values must be integers or Fractions."
        raise ValueError(msg)
    result: dict[Monomial, Fraction] = {}
    for term, coefficient in polynomial.coefficients.items():
        remaining = tuple(symbol for symbol in term if symbol not in values)
        scaled = coefficient
        for symbol in term:
            if symbol in values:
                scaled *= values[symbol]
        result[remaining] = result.get(remaining, Fraction()) + scaled
    return Polynomial(result)


def compare_boundary_value(
    expression: Tree, values: Mapping[str, int | Fraction], expected: int | Fraction
) -> PolynomialComparison:
    """Compare an expression at fixed coordinates with an exact expected value.

    Normalize the original expression before substituting, so a boundary value
    cannot mask an unsupported operator or singular denominator. This checks
    equality at a boundary, not the existence or value of a general limit.
    Physical units and the independent-variable domain are caller obligations.
    """
    if not isinstance(expected, (int, Fraction)):
        msg = "Expected boundary value must be an integer or Fraction."
        raise ValueError(msg)
    try:
        polynomial = as_polynomial(expression)
    except PolynomialAnalysisError as error:
        return PolynomialComparison("unknown", None, str(error))
    terms = dict(substitute_polynomial_values(polynomial, values).coefficients)
    terms[()] = terms.get((), Fraction()) - expected
    residual = Polynomial(terms)
    return PolynomialComparison("identical" if residual.is_zero else "different", residual)
