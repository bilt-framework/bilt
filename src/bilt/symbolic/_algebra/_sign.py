"""Sufficient sign certificates for exact rational polynomials."""

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Mapping

    from bilt.symbolic._algebra._polynomial import Monomial, Polynomial

type SignAssumption = Literal["nonnegative", "nonpositive"]
type PolynomialSign = Literal["zero", "nonnegative", "nonpositive", "unknown"]


@dataclass(frozen=True, slots=True)
class SignAnalysis:
    """A conditional sign certificate, never a claim of domain feasibility."""

    sign: PolynomialSign
    assumptions: tuple[tuple[str, SignAssumption], ...]
    unresolved_terms: tuple[Monomial, ...] = ()


def _term_sign(term: Monomial, assumptions: Mapping[str, SignAssumption], *, negative: bool) -> PolynomialSign:
    for symbol, power in Counter(term).items():
        if power % 2 == 0:
            continue
        assumption = assumptions.get(symbol)
        if assumption is None:
            return "unknown"
        if assumption == "nonpositive":
            negative = not negative
    return "nonpositive" if negative else "nonnegative"


def analyze_polynomial_sign(polynomial: Polynomial, assumptions: Mapping[str, SignAssumption]) -> SignAnalysis:
    """Prove a weak sign by summing terms of a common weak sign.

    Even powers are nonnegative over the reals; odd powers require explicit
    sign assumptions. Mixed-sign terms remain unknown, not disproven. No
    factorization, inequality solving, strict positivity, or feasibility
    analysis is attempted. Coefficients and assumptions refer to coherent
    scalar magnitudes, with physical dimensionality checked by the caller.
    """
    if any(value not in ("nonnegative", "nonpositive") for value in assumptions.values()):
        msg = "Unsupported polynomial sign assumption."
        raise ValueError(msg)
    recorded = tuple(sorted(assumptions.items()))
    if polynomial.is_zero:
        return SignAnalysis("zero", recorded)
    signs = {
        term: _term_sign(term, assumptions, negative=coefficient < 0)
        for term, coefficient in polynomial.coefficients.items()
    }
    distinct = set(signs.values())
    if distinct == {"nonnegative"}:
        return SignAnalysis("nonnegative", recorded)
    if distinct == {"nonpositive"}:
        return SignAnalysis("nonpositive", recorded)
    return SignAnalysis("unknown", recorded, tuple(sorted(signs)))
