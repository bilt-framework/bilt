"""Evaluate automatically discovered homogeneous relationships at an operating point."""

import dataclasses
import math
import typing

from bilt._backend._python import PYTHON_BACKEND
from bilt._base_error import BiltError
from bilt.units._units import BASE_UNIT_SYSTEM

from ._evaluation import collect_operating_values, evaluate_scalar_product, lower_scalar_values
from ._homogeneous_invariants import discover_homogeneous_invariants

if typing.TYPE_CHECKING:
    from collections.abc import Mapping
    from fractions import Fraction

    from bilt._backend import Backend
    from bilt.core._system._implementation import Implementation
    from bilt.symbolic._algebra._polynomial import Monomial, Polynomial
    from bilt.units import Dimension, Quantity

    from ._evaluation import ValueSource
    from ._homogeneous_invariants import HomogeneousDiscovery, HomogeneousInvariant


@dataclasses.dataclass(frozen=True)
class InvariantTerm:
    """A discovered product, its exact weight and evaluated quantities."""

    factors: Monomial
    coefficient: Fraction
    value: Quantity
    contribution: Quantity


@dataclasses.dataclass(frozen=True)
class BalanceEvaluation:
    """Numerical result independent of the symbolic certificate."""

    status: typing.Literal["satisfied", "violated", "unavailable"]
    terms: tuple[InvariantTerm, ...]
    residual: Quantity | None
    relative_error: float | None
    sources: dict[str, ValueSource]
    reason: str | None = None

    @property
    def all_supplied(self) -> bool:
        """True when all required values were supplied, not computed by the model."""
        return self.status != "unavailable" and "computed" not in self.sources.values()


@dataclasses.dataclass(frozen=True)
class InvariantCheck:
    """Operating-point assessment, separate from the symbolic certificate."""

    invariant: HomogeneousInvariant
    status: typing.Literal["satisfied", "violated", "unavailable"]
    terms: tuple[InvariantTerm, ...]
    residual: Quantity | None
    relative_error: float | None
    sources: dict[str, ValueSource]
    reason: str | None = None

    @property
    def all_supplied(self) -> bool:
        """True when all required values were supplied, not computed by the model."""
        return self.status != "unavailable" and "computed" not in self.sources.values()


@dataclasses.dataclass(frozen=True)
class InvariantAssessment:
    """Symbolic discovery and numerical checks for all discovered dimensions."""

    discovery: HomogeneousDiscovery
    checks: tuple[InvariantCheck, ...]


def _required(invariant: HomogeneousInvariant) -> set[str]:
    return {port for term in invariant.identity.residual.coefficients for port in term}


def _evaluate_terms(
    dimension: Dimension, polynomial: Polynomial, values: Mapping[str, float]
) -> tuple[tuple[InvariantTerm, ...], Quantity, float]:
    unit = BASE_UNIT_SYSTEM.coherent_unit(dimension)
    terms: list[InvariantTerm] = []
    contributions: list[float] = []
    for factors, coefficient in sorted(polynomial.coefficients.items()):
        value = evaluate_scalar_product(factors, values)
        contribution = float(coefficient) * value
        if not math.isfinite(value) or not math.isfinite(contribution):
            message = "Non-finite invariant term."
            raise ValueError(message)
        terms.append(InvariantTerm(factors, coefficient, value * unit, contribution * unit))
        contributions.append(contribution)
    residual = math.fsum(contributions)
    scale = math.fsum(abs(value) for value in contributions)
    if not math.isfinite(residual) or not math.isfinite(scale):
        message = "Non-finite invariant residual."
        raise ValueError(message)
    return tuple(terms), residual * unit, abs(residual) / scale if scale else 0.0


def evaluate_balance(  # noqa: PLR0913
    implementation: Implementation,
    dimension: Dimension,
    polynomial: Polynomial,
    values: dict[str, object],
    *,
    sources: dict[str, ValueSource],
    errors: Mapping[str, str],
    rtol: float,
) -> BalanceEvaluation:
    """Assess a homogeneous polynomial using the shared scalar audit path."""
    required = {port for term in polynomial.coefficients for port in term}
    provenance = {port: sources[port] for port in sorted(required & sources.keys())}
    if missing := required - values.keys():
        reason = "; ".join(f"{port}: {errors.get(port, 'Missing value.')}" for port in sorted(missing))
        return BalanceEvaluation("unavailable", (), None, None, provenance, reason)
    try:
        lowered = lower_scalar_values(implementation, "invariant assessment", {port: values[port] for port in required})
        terms, residual, relative_error = _evaluate_terms(dimension, polynomial, lowered)
    except (BiltError, ArithmeticError, ValueError, TypeError, KeyError, NotImplementedError) as error:
        return BalanceEvaluation("unavailable", (), None, None, provenance, str(error))
    status: typing.Literal["satisfied", "violated"] = "satisfied" if relative_error <= rtol else "violated"
    return BalanceEvaluation(status, terms, residual, relative_error, provenance)


def _check(  # noqa: PLR0913
    implementation: Implementation,
    invariant: HomogeneousInvariant,
    values: dict[str, object],
    sources: dict[str, ValueSource],
    errors: Mapping[str, str],
    *,
    rtol: float,
) -> InvariantCheck:
    result = evaluate_balance(
        implementation,
        invariant.dimension,
        invariant.identity.residual,
        values,
        sources=sources,
        errors=errors,
        rtol=rtol,
    )
    return InvariantCheck(
        invariant, result.status, result.terms, result.residual, result.relative_error, result.sources, result.reason
    )


def assess_homogeneous_invariants(
    implementation: Implementation,
    inputs: Mapping[str, object],
    *,
    observations: Mapping[str, object] | None = None,
    backend: Backend = PYTHON_BACKEND,
    rtol: float = 1e-9,
) -> InvariantAssessment:
    """Discover and evaluate all supported dimensional boundary relationships.

    No target dimension or output port is required. Evaluate missing factors
    jointly via normal Bilt planning and use coherent scalar magnitudes for
    the polynomial terms, returning quantities in the derived dimension.
    Observations replace values for assessment only, never solver inputs or
    intermediates. Relative error is abs(residual) / sum(abs(contributions)).
    A model-computed zero is not independent physical validation.
    """
    if not math.isfinite(rtol) or rtol < 0:
        message = "Relative tolerance must be finite and nonnegative."
        raise ValueError(message)
    discovery = discover_homogeneous_invariants(implementation)
    required = {port for invariant in discovery.identities for port in _required(invariant)}
    present, sources, errors = collect_operating_values(implementation, inputs, required, observations, backend)
    checks = tuple(
        _check(implementation, invariant, present, sources, errors, rtol=rtol) for invariant in discovery.identities
    )
    return InvariantAssessment(discovery, checks)
