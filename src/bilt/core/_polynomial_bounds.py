"""Verify non-negativity and inclusive bounds on expanded scalar polynomials."""

from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Literal

from bilt.core._mathematical_properties import NonNegative
from bilt.symbolic._algebra._polynomial import Polynomial
from bilt.symbolic._algebra._sign import SignAnalysis, analyze_polynomial_sign

if TYPE_CHECKING:
    from collections.abc import Mapping

    from bilt.core._mathematical_properties import Bounds
    from bilt.symbolic._algebra._sign import SignAssumption


@dataclass(frozen=True, slots=True)
class BoundVerification:
    """A residual that must be nonnegative and its conditional sign certificate."""

    residual: Polynomial
    analysis: SignAnalysis

    @property
    def status(self) -> Literal["proven", "unknown"]:
        """A weak nonpositive sign alone does not establish a violation."""
        return "proven" if self.analysis.sign in ("nonnegative", "zero") else "unknown"


@dataclass(frozen=True, slots=True)
class BoundsVerification:
    """Evidence for the requested lower and upper bounds."""

    lower: BoundVerification | None
    upper: BoundVerification | None

    @property
    def status(self) -> Literal["proven", "unknown"]:
        """Every requested bound must have a nonnegative residual certificate."""
        checks = (check for check in (self.lower, self.upper) if check is not None)
        return "proven" if all(check.status == "proven" for check in checks) else "unknown"


def verify_polynomial_bounds(
    polynomial: Polynomial,
    property_: Bounds[str] | NonNegative[str],
    assumptions: Mapping[str, SignAssumption],
) -> BoundsVerification:
    """Verify a property of an already expanded, dimension-checked quantity.

    The caller binds the quantity selector to this polynomial, establishes its
    independent coordinates and supplies assumptions about those coordinates
    only. Bounds are exact coherent magnitudes. This proves a sufficient
    condition, not the feasibility of the assumed physical domain.
    """
    symbols = {symbol for term in polynomial.coefficients for symbol in term}
    if property_.quantity in assumptions or property_.quantity in symbols:
        msg = "Expand the checked quantity before verifying its bounds; do not assume its sign."
        raise ValueError(msg)
    lower = 0 if isinstance(property_, NonNegative) else property_.lower
    upper = None if isinstance(property_, NonNegative) else property_.upper

    def check(value: int | Fraction, *, is_lower: bool) -> BoundVerification:
        if not isinstance(value, (int, Fraction)):
            msg = "Bounds must be integers or Fractions."
            raise TypeError(msg)
        coefficients = {
            term: coefficient if is_lower else -coefficient for term, coefficient in polynomial.coefficients.items()
        }
        coefficients[()] = coefficients.get((), Fraction()) + (-value if is_lower else value)
        residual = Polynomial(coefficients)
        return BoundVerification(residual, analyze_polynomial_sign(residual, assumptions))

    return BoundsVerification(
        None if lower is None else check(lower, is_lower=True),
        None if upper is None else check(upper, is_lower=False),
    )
