"""Verify scalar monotonicity and convexity using conditional derivative signs."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from bilt.core._mathematical_properties import Convexity
from bilt.core._symbolic_boundary import symbol_names
from bilt.symbolic._algebra._polynomial import PolynomialAnalysisError, as_polynomial
from bilt.symbolic._algebra._sign import SignAnalysis, analyze_polynomial_sign
from bilt.symbolic._differentiation import jvp_tree
from bilt.symbolic._errors import BiltSymbolicError
from bilt.symbolic._tree import int_tree

if TYPE_CHECKING:
    from collections.abc import Mapping

    from bilt.core._mathematical_properties import Monotonicity
    from bilt.symbolic._algebra._polynomial import Polynomial
    from bilt.symbolic._algebra._sign import SignAssumption
    from bilt.symbolic._tree import Tree


@dataclass(frozen=True, slots=True)
class DerivativeSignVerification:
    """A conditional certificate for a first or second derivative."""

    expected: Literal["nonnegative", "nonpositive"]
    derivative: Polynomial | None = None
    analysis: SignAnalysis | None = None
    reason: str | None = None

    @property
    def status(self) -> Literal["proven", "unknown"]:
        """A failed sufficient sign test is not a proof of a violation."""
        if self.analysis is not None and self.analysis.sign in ("zero", self.expected):
            return "proven"
        return "unknown"


def verify_derivative_sign(
    expression: Tree,
    property_: Monotonicity[str] | Convexity[str],
    assumptions: Mapping[str, SignAssumption],
) -> DerivativeSignVerification:
    """Verify a bound property on an already expanded scalar expression.

    The caller supplies a dimension-checked expression of the selected
    quantity and establishes independence, real scalar semantics and the
    applicable interval or convex domain. Assumptions constrain independent
    coordinates only. Joint convexity is deliberately not implemented.
    """
    if isinstance(property_, Convexity):
        if len(property_.wrt) != 1:
            return DerivativeSignVerification("nonnegative", reason="Only scalar convexity is supported.")
        wrt = property_.wrt[0]
        expected: Literal["nonnegative", "nonpositive"] = "nonnegative"
        order = 2
    else:
        wrt = property_.wrt
        expected = "nonnegative" if property_.increasing else "nonpositive"
        order = 1
    boundary = (wrt, *property_.held_constant)
    if len(set(boundary)) != len(boundary) or property_.quantity in boundary:
        msg = "Derivative sign requires distinct dependent and independent roles."
        raise ValueError(msg)
    if not set(assumptions) <= set(boundary):
        msg = "Sign assumptions must concern independent coordinates only."
        raise ValueError(msg)
    if not symbol_names(expression) <= set(boundary):
        return DerivativeSignVerification(expected, reason="Expression has unresolved independent coordinates.")
    try:
        as_polynomial(expression)
        derivative = expression
        for _ in range(order):
            derivative = jvp_tree(derivative, {wrt: int_tree(1)})
        polynomial = as_polynomial(derivative)
        return DerivativeSignVerification(expected, polynomial, analyze_polynomial_sign(polynomial, assumptions))
    except (PolynomialAnalysisError, BiltSymbolicError) as error:
        return DerivativeSignVerification(expected, reason=str(error))
