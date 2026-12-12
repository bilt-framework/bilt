"""Sufficient affine constraints for nonnegative polynomial families."""

from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Literal

from bilt.symbolic._algebra._polynomial import PolynomialAnalysisError
from bilt.symbolic._algebra._sign import _term_sign

if TYPE_CHECKING:
    from collections.abc import Mapping

    from bilt.symbolic._algebra._polynomial import Monomial, Polynomial
    from bilt.symbolic._algebra._sign import SignAssumption


@dataclass(frozen=True, slots=True)
class CoefficientSignConstraint:
    """Affine condition on coherent coefficient magnitudes.

    The dot product with parameters plus the last entry must be
    nonnegative, or zero when a state monomial has no known sign.
    """

    state_monomial: Monomial
    row: tuple[Fraction, ...]
    requirement: Literal["nonnegative", "zero"]


def sign_constraints(
    polynomial: Polynomial, parameters: tuple[str, ...], assumptions: Mapping[str, SignAssumption]
) -> tuple[CoefficientSignConstraint, ...]:
    """Derive a sufficient (not generally necessary) termwise sign certificate."""
    if not parameters or len(set(parameters)) != len(parameters) or set(parameters) & assumptions.keys():
        msg = "Sign certification requires distinct parameters and state-only assumptions."
        raise ValueError(msg)
    if any(sign not in ("nonnegative", "nonpositive") for sign in assumptions.values()):
        msg = "Unsupported state sign assumption."
        raise ValueError(msg)
    groups: dict[Monomial, list[Fraction]] = {}
    for term, value in polynomial.coefficients.items():
        selected = tuple(name for name in term if name in parameters)
        if len(selected) > 1:
            msg = "Sign residual is nonlinear in the selected coefficients."
            raise PolynomialAnalysisError(msg)
        monomial = tuple(name for name in term if name not in parameters)
        row = groups.setdefault(monomial, [Fraction()] * (len(parameters) + 1))
        row[parameters.index(selected[0]) if selected else len(parameters)] += value
    constraints = []
    for monomial, row in sorted(groups.items()):
        if not any(row):
            continue
        sign = _term_sign(monomial, assumptions, negative=False)
        signed_row = tuple(-value for value in row) if sign == "nonpositive" else tuple(row)
        requirement: Literal["nonnegative", "zero"] = "zero" if sign == "unknown" else "nonnegative"
        constraints.append(CoefficientSignConstraint(monomial, signed_row, requirement))
    return tuple(constraints)
