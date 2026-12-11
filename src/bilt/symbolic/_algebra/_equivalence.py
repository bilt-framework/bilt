"""Exact comparison of supported symbolic scalar polynomial expressions."""

from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Literal

from bilt.symbolic._algebra._polynomial import Polynomial, PolynomialAnalysisError, as_polynomial

if TYPE_CHECKING:
    from bilt.symbolic._tree import Tree


@dataclass(frozen=True, slots=True)
class PolynomialComparison:
    """Formal polynomial comparison; not a physical applicability judgement."""

    status: Literal["identical", "different", "unknown"]
    residual: Polynomial | None
    reason: str | None = None


def compare_polynomial_expressions(
    left: Tree, right: Tree, *, max_degree: int = 4, max_terms: int = 256
) -> PolynomialComparison:
    """Normalize both sides, then compare their exact rational coefficients.

    Callers must check physical dimensions and establish independent variables,
    admissible domains and expression definedness. A nonzero formal polynomial
    is not evidence of a violation at a particular operating point or under
    additional constraints. Unsupported expressions remain unknown, even if
    they are structurally identical.
    """
    if max_degree < 0 or max_terms < 1:
        msg = "max_degree must be nonnegative and max_terms must be positive."
        raise ValueError(msg)
    try:
        lhs = as_polynomial(left, max_degree=max_degree, max_terms=max_terms)
        rhs = as_polynomial(right, max_degree=max_degree, max_terms=max_terms)
    except PolynomialAnalysisError as error:
        return PolynomialComparison("unknown", None, str(error))
    terms = dict(lhs.coefficients)
    for term, coefficient in rhs.coefficients.items():
        terms[term] = terms.get(term, Fraction()) - coefficient
    residual = Polynomial(terms)
    if len(residual.coefficients) > max_terms:
        return PolynomialComparison("unknown", None, "Residual exceeds polynomial term budget.")
    return PolynomialComparison("identical" if residual.is_zero else "different", residual)
