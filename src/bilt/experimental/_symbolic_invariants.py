"""Check numerical invariant candidates by exact combinations of declared residuals."""

import dataclasses
import math
import typing
from fractions import Fraction

from bilt._backend._python import PYTHON_BACKEND
from bilt.core._dimensional_analysis import dimensionality_of
from bilt.core._equation import BasicEquation
from bilt.symbolic._algebra._expr_ops import make_sub
from bilt.symbolic._algebra._polynomial import PolynomialAnalysisError, as_polynomial
from bilt.symbolic._expressions import Expr

from ._invariants import discover_linear_invariants

if typing.TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from bilt._backend import Backend
    from bilt.core._system._implementation import Implementation
    from bilt.symbolic._algebra._polynomial import Monomial
    from bilt.units import Dimension

    from ._invariants import LinearInvariant

_MAX_EQUATIONS = 64


@dataclasses.dataclass(frozen=True)
class InvariantVerification:
    """A numerical candidate and an optional exact algebraic certificate."""

    candidate: LinearInvariant
    status: typing.Literal["verified", "unverified"]
    exact_coefficients: dict[str, Fraction]
    equation_weights: dict[str, Fraction]
    reason: str | None = None


def _rationalise(candidate: LinearInvariant, tolerance: float, max_denominator: int) -> dict[str, Fraction]:
    """Propose exact ratios; the subsequent identity check must justify them."""
    if len(candidate.coefficients) < 2 or not all(  # noqa: PLR2004
        math.isfinite(value) and value != 0 for value in candidate.coefficients.values()
    ):
        return {}
    scale = max(abs(value) for value in candidate.coefficients.values())
    result: dict[str, Fraction] = {}
    for port, value in candidate.coefficients.items():
        normalised = value / scale
        rational = Fraction(str(normalised)).limit_denominator(max_denominator)
        if not rational or not math.isclose(float(rational), normalised, rel_tol=tolerance, abs_tol=0):
            return {}
        result[port] = rational
    return result


def _candidate_dimension(implementation: Implementation, candidate: LinearInvariant) -> Dimension | None:
    declarations = implementation._port_declarations  # noqa: SLF001
    dimensions: set[Dimension] = set()
    for port in candidate.coefficients:
        declaration = declarations.get(port)
        if declaration is None or declaration.absolute or declaration.over_a_domain:
            return None
        dimensions.add(declaration.dimensionality)
    if len(dimensions) != 1:
        return None
    dimension = next(iter(dimensions))
    return dimension if str(dimension) == candidate.dimension else None


def _residuals(implementation: Implementation, dimension: Dimension) -> dict[str, dict[Monomial, Fraction]]:
    """Use direct, relative, scalar-compatible equations of the target dimension."""
    declarations = implementation._port_declarations  # noqa: SLF001
    dimensions = {port: declaration.dimensionality for port, declaration in declarations.items()}
    residuals: dict[str, dict[Monomial, Fraction]] = {}
    for component in implementation._components.values():  # noqa: SLF001
        if not isinstance(component, BasicEquation) or component.__bilt_sub_systems__:
            continue
        tree = component.__bilt_equation_tree__
        if not tree.is_equality or any(
            port not in declarations or declarations[port].absolute or declarations[port].over_a_domain
            for port in component.__bilt_parameters__
        ):
            continue
        residual = make_sub(Expr(tree.left), Expr(tree.right)).tree
        try:
            if dimensionality_of(residual, dimensions) != dimension:
                continue
            polynomial = as_polynomial(residual)
        except PolynomialAnalysisError:
            continue
        residuals[component.__bilt_name__] = dict(polynomial.coefficients)
    return residuals


def _subtract_multiple[K](target: dict[K, Fraction], source: Mapping[K, Fraction], factor: Fraction) -> None:
    for key, value in source.items():
        updated = target.get(key, Fraction()) - factor * value
        if updated:
            target[key] = updated
        else:
            target.pop(key, None)


def _reduce(
    row: dict[Monomial, Fraction],
    weights: dict[str, Fraction],
    basis: dict[Monomial, tuple[dict[Monomial, Fraction], dict[str, Fraction]]],
) -> None:
    """Eliminate leading monomials using exact arithmetic, retaining provenance."""
    while row:
        pivot = min(row)
        if pivot not in basis:
            return
        polynomial, provenance = basis[pivot]
        factor = row[pivot] / polynomial[pivot]
        _subtract_multiple(row, polynomial, factor)
        _subtract_multiple(weights, provenance, factor)


def _certificate(
    residuals: Mapping[str, dict[Monomial, Fraction]], coefficients: Mapping[str, Fraction]
) -> dict[str, Fraction] | None:
    """Find a constant-coefficient combination equal to the target polynomial."""
    basis: dict[Monomial, tuple[dict[Monomial, Fraction], dict[str, Fraction]]] = {}
    for name, residual in sorted(residuals.items()):
        row = dict(residual)
        weights = {name: Fraction(1)}
        _reduce(row, weights, basis)
        if row:
            basis[min(row)] = (row, weights)
    target: dict[Monomial, Fraction] = {(port,): coefficient for port, coefficient in coefficients.items()}
    weights: dict[str, Fraction] = {}
    _reduce(target, weights, basis)
    if target:
        return None
    return {name: -weight for name, weight in weights.items()}


def verify_linear_invariant(
    implementation: Implementation,
    candidate: LinearInvariant,
    *,
    coefficient_tolerance: float = 1e-9,
    max_denominator: int = 10_000,
) -> InvariantVerification:
    """Attempt an exact certificate for a rationalisation of a numerical candidate.

    A certificate is a constant-coefficient sum of same-dimension polynomial
    equation residuals, equal to the reported rational relationship. Floating
    literals are interpreted using the decimal spelling of their stored
    coherent magnitudes. Failure to find a certificate is not disproof.
    """
    if not math.isfinite(coefficient_tolerance) or not 0 < coefficient_tolerance < 1 or max_denominator < 1:
        message = "Supply a coefficient tolerance between zero and one and a positive denominator bound."
        raise ValueError(message)
    dimension = _candidate_dimension(implementation, candidate)
    coefficients = _rationalise(candidate, coefficient_tolerance, max_denominator)
    if dimension is None or not coefficients:
        return InvariantVerification(
            candidate, "unverified", {}, {}, "Invalid dimensions or no rational approximation."
        )
    residuals = _residuals(implementation, dimension)
    if len(residuals) > _MAX_EQUATIONS:
        return InvariantVerification(candidate, "unverified", coefficients, {}, "Equation budget exceeded.")
    weights = _certificate(residuals, coefficients)
    if weights is None:
        return InvariantVerification(
            candidate, "unverified", coefficients, {}, "No exact combination of supported equation residuals."
        )
    return InvariantVerification(candidate, "verified", coefficients, weights)


def discover_verified_invariants(  # noqa: PLR0913
    implementation: Implementation,
    scenarios: Sequence[Mapping[str, object]],
    *,
    validation_scenarios: Sequence[Mapping[str, object]],
    backend: Backend = PYTHON_BACKEND,
    tolerance: float = 1e-9,
    maximum_terms: int = 5,
) -> tuple[InvariantVerification, ...]:
    """Reuse numerical discovery and attach an exact certificate where possible."""
    candidates = discover_linear_invariants(
        implementation,
        scenarios,
        validation_scenarios=validation_scenarios,
        backend=backend,
        tolerance=tolerance,
        maximum_terms=maximum_terms,
    )
    return tuple(
        verify_linear_invariant(implementation, candidate, coefficient_tolerance=tolerance) for candidate in candidates
    )
