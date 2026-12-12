"""Derive sufficient sign constraints for bound constitutive properties."""

from fractions import Fraction
from typing import TYPE_CHECKING

from bilt.core._mathematical_properties import Bounds, Convexity, Monotonicity, NonNegative
from bilt.symbolic._algebra._coefficient_sign import sign_constraints
from bilt.symbolic._algebra._polynomial import Polynomial, PolynomialAnalysisError

if TYPE_CHECKING:
    from collections.abc import Mapping

    from bilt.symbolic._algebra._coefficient_sign import CoefficientSignConstraint
    from bilt.symbolic._algebra._polynomial import Monomial
    from bilt.symbolic._algebra._sign import SignAssumption


def derivative(polynomial: Polynomial, coordinate: str) -> Polynomial:
    """Differentiate an exact polynomial while holding every other symbol fixed."""
    terms: dict[Monomial, Fraction] = {}
    for term, value in polynomial.coefficients.items():
        power = term.count(coordinate)
        if power:
            reduced = list(term)
            reduced.remove(coordinate)
            terms[tuple(reduced)] = value * power
    return Polynomial(terms)


def _bound_residual(polynomial: Polynomial, bound: int | Fraction, *, lower: bool) -> Polynomial:
    if not isinstance(bound, (int, Fraction)):
        msg = "Bounds must be integers or Fractions."
        raise TypeError(msg)
    terms = {term: value if lower else -value for term, value in polynomial.coefficients.items()}
    terms[()] = terms.get((), Fraction()) + (-bound if lower else bound)
    return Polynomial(terms)


def _residuals(
    property_: Bounds[str] | NonNegative[str] | Monotonicity[str] | Convexity[str],
    polynomial: Polynomial,
    independent: frozenset[str],
) -> tuple[Polynomial, ...]:
    if isinstance(property_, NonNegative):
        return (polynomial,)
    if isinstance(property_, Bounds):
        return (
            *((_bound_residual(polynomial, property_.lower, lower=True),) if property_.lower is not None else ()),
            *((_bound_residual(polynomial, property_.upper, lower=False),) if property_.upper is not None else ()),
        )
    if isinstance(property_, Convexity):
        if len(property_.wrt) != 1:
            msg = "Only scalar convexity is supported."
            raise PolynomialAnalysisError(msg)
        coordinate = property_.wrt[0]
    else:
        coordinate = property_.wrt
    roles = (coordinate, *property_.held_constant)
    if frozenset(roles) != independent or len(set(roles)) != len(roles):
        msg = "Derivative sign must specify the complete distinct state boundary."
        raise ValueError(msg)
    first = derivative(polynomial, coordinate)
    if isinstance(property_, Convexity):
        return (derivative(first, coordinate),)
    return (first if property_.increasing else Polynomial({term: -v for term, v in first.coefficients.items()}),)


def property_sign_constraints(
    property_: Bounds[str] | NonNegative[str] | Monotonicity[str] | Convexity[str],
    family: Mapping[str, Polynomial],
    independent: frozenset[str],
    parameters: tuple[str, ...],
    assumptions: Mapping[str, SignAssumption],
) -> tuple[CoefficientSignConstraint, ...]:
    """Return sufficient affine coefficient conditions for one sign property."""
    if property_.quantity not in family or property_.quantity in independent or property_.quantity in parameters:
        msg = "Sign property requires a declared dependent quantity."
        raise ValueError(msg)
    return tuple(
        condition
        for residual in _residuals(property_, family[property_.quantity], independent)
        for condition in sign_constraints(residual, parameters, assumptions)
    )
