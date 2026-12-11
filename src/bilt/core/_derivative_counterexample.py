"""Validate scalar derivative counterexamples on certified local coordinate slices."""

from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Literal

from bilt._base_error import BiltError
from bilt.core._local_admissibility import certify_local_coordinate
from bilt.core._mathematical_properties import Convexity, DifferentialIdentity, Monotonicity
from bilt.core._property_expansion import expand_property_quantities
from bilt.symbolic._algebra._boundary_values import substitute_polynomial_values
from bilt.symbolic._algebra._polynomial import PolynomialAnalysisError, as_polynomial

if TYPE_CHECKING:
    from collections.abc import Mapping

    from bilt.core._local_admissibility import LocalAdmissibility
    from bilt.core._property_verification import PropertyVerification
    from bilt.core._system._implementation import Implementation
    from bilt.symbolic._algebra._polynomial import Polynomial

type DerivativeProperty = DifferentialIdentity[str] | Monotonicity[str] | Convexity[str]


@dataclass(frozen=True, slots=True)
class DerivativeCounterexample:
    """Conditional derivative violation with an exact local equation certificate."""

    status: Literal["violated", "not_violated", "unknown"]
    local: LocalAdmissibility | None = None
    derivative: Fraction | None = None
    expected: Fraction | None = None
    residual: Fraction | None = None
    reason: str | None = None


def _derivative_at(polynomial: Polynomial, varying: str, centre: Fraction, order: int) -> Fraction:
    """Evaluate a univariate polynomial derivative directly using exact coefficients."""
    result = Fraction()
    for term, coefficient in polynomial.coefficients.items():
        if any(name != varying for name in term):
            msg = "Derivative slice has unresolved coordinates."
            raise PolynomialAnalysisError(msg)
        degree = len(term)
        if degree >= order:
            factor = coefficient
            for offset in range(order):
                factor *= degree - offset
            result += factor * centre ** (degree - order)
    return result


def _evaluate_slice(
    implementation: Implementation, property_: DerivativeProperty, local: LocalAdmissibility
) -> DerivativeCounterexample:
    coordinates = dict(local.coordinates)
    fixed = {name: value for name, value in coordinates.items() if name != local.varying}
    quantities = (
        (property_.quantity, property_.equals) if isinstance(property_, DifferentialIdentity) else (property_.quantity,)
    )
    expansions = expand_property_quantities(implementation, quantities, frozenset(coordinates))
    polynomial = substitute_polynomial_values(as_polynomial(expansions[0].expression), fixed)
    derivative = _derivative_at(
        polynomial, local.varying, coordinates[local.varying], 2 if isinstance(property_, Convexity) else 1
    )
    expected = Fraction()
    if isinstance(property_, DifferentialIdentity):
        evaluated = substitute_polynomial_values(as_polynomial(expansions[1].expression), coordinates)
        if evaluated.coefficients.keys() - {()}:
            msg = "Expected identity value has unresolved coordinates."
            raise PolynomialAnalysisError(msg)
        expected = evaluated.coefficients.get((), Fraction())
        residual = derivative - expected
        violated = residual != 0
    else:
        residual = -derivative if isinstance(property_, Monotonicity) and not property_.increasing else derivative
        violated = residual < 0
    return DerivativeCounterexample("violated" if violated else "not_violated", local, derivative, expected, residual)


def validate_derivative_counterexample(  # noqa: PLR0911
    implementation: Implementation,
    verification: PropertyVerification,
    coordinates: Mapping[str, int | Fraction],
) -> DerivativeCounterexample:
    """Recompute a scalar derivative at a certified interior point.

    The candidate residual is never trusted. Exact polynomial differentiation
    on the reconstructed slice establishes a violation of the expected
    derivative identity or sign. Physical context and external domain
    restrictions remain caller obligations; joint convexity is unsupported.
    """
    if coordinates.keys() != verification.independent:
        msg = "Counterexample coordinates must match the independent boundary."
        raise ValueError(msg)
    property_ = verification.property
    if verification.status == "proven" or not isinstance(property_, (DifferentialIdentity, Monotonicity, Convexity)):
        return DerivativeCounterexample("unknown", reason="No unresolved scalar derivative property.")
    if isinstance(property_, Convexity):
        if len(property_.wrt) != 1:
            return DerivativeCounterexample("unknown", reason="Joint convexity is not supported.")
        varying = property_.wrt[0]
    else:
        varying = property_.wrt
    roles = (varying, *property_.held_constant)
    if len(set(roles)) != len(roles) or frozenset(roles) != verification.independent or property_.quantity in roles:
        return DerivativeCounterexample("unknown", reason="Invalid derivative coordinate roles.")
    declarations = implementation.system.__bilt_port_declarations__
    if isinstance(property_, DifferentialIdentity) and (
        property_.equals in roles
        or declarations[property_.quantity].dimensionality / declarations[varying].dimensionality
        != declarations[property_.equals].dimensionality
    ):
        return DerivativeCounterexample("unknown", reason="Incompatible differential identity roles or dimensions.")
    local = certify_local_coordinate(
        implementation, coordinates, varying=varying, assumptions=dict(verification.assumptions)
    )
    if local.status != "certified":
        return DerivativeCounterexample("unknown", local, reason=local.reason)
    try:
        return _evaluate_slice(implementation, property_, local)
    except (BiltError, PolynomialAnalysisError, NotImplementedError) as error:
        return DerivativeCounterexample("unknown", local, reason=str(error))
