"""Evaluate automatically discovered homogeneous relationships at an operating point."""

import dataclasses
import math
import typing

from bilt._backend._python import PYTHON_BACKEND
from bilt._base_error import BiltError
from bilt.units._units import BASE_UNIT_SYSTEM

from ._evaluation import lower_scalar_values, retrieve_missing
from ._homogeneous_invariants import discover_homogeneous_invariants

if typing.TYPE_CHECKING:
    from collections.abc import Mapping
    from fractions import Fraction

    from bilt._backend import Backend
    from bilt.core._system._implementation import Implementation
    from bilt.symbolic._algebra._polynomial import Monomial
    from bilt.units import Quantity

    from ._homogeneous_invariants import HomogeneousDiscovery, HomogeneousInvariant

type ValueSource = typing.Literal["input", "observation", "computed"]


@dataclasses.dataclass(frozen=True)
class InvariantTerm:
    """A discovered product, its exact weight and evaluated quantities."""

    factors: Monomial
    coefficient: Fraction
    value: Quantity
    contribution: Quantity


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
    invariant: HomogeneousInvariant, values: Mapping[str, float]
) -> tuple[tuple[InvariantTerm, ...], Quantity, float]:
    unit = BASE_UNIT_SYSTEM.coherent_unit(invariant.dimension)
    terms: list[InvariantTerm] = []
    contributions: list[float] = []
    for factors, coefficient in sorted(invariant.identity.residual.coefficients.items()):
        value = math.prod(values[port] for port in factors)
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


def _check(  # noqa: PLR0913
    implementation: Implementation,
    invariant: HomogeneousInvariant,
    values: dict[str, object],
    sources: dict[str, ValueSource],
    errors: Mapping[str, str],
    *,
    rtol: float,
) -> InvariantCheck:
    required = _required(invariant)
    provenance = {port: sources[port] for port in sorted(required & sources.keys())}
    if missing := required - values.keys():
        reason = "; ".join(f"{port}: {errors.get(port, 'Missing value.')}" for port in sorted(missing))
        return InvariantCheck(invariant, "unavailable", (), None, None, provenance, reason)
    try:
        lowered = lower_scalar_values(implementation, "invariant assessment", {port: values[port] for port in required})
        terms, residual, relative_error = _evaluate_terms(invariant, lowered)
    except (BiltError, ArithmeticError, ValueError, TypeError, KeyError, NotImplementedError) as error:
        return InvariantCheck(invariant, "unavailable", (), None, None, provenance, str(error))
    status: typing.Literal["satisfied", "violated"] = "satisfied" if relative_error <= rtol else "violated"
    return InvariantCheck(invariant, status, terms, residual, relative_error, provenance)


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
    original = dict(inputs)
    observed = dict(observations or {})
    if overlap := original.keys() & observed.keys():
        message = f"Observations duplicate solver inputs: {sorted(overlap)}."
        raise ValueError(message)
    discovery = discover_homogeneous_invariants(implementation)
    required = {port for invariant in discovery.identities for port in _required(invariant)}
    targets = tuple(sorted(required - original.keys() - observed.keys()))
    values = dict(original)
    errors = retrieve_missing(implementation, original, values, targets, backend)
    sources: dict[str, ValueSource] = dict.fromkeys(values, "computed")
    for port in original:
        sources[port] = "input"
    for port in observed:
        sources[port] = "observation"
    present = values | original | observed
    checks = tuple(
        _check(implementation, invariant, present, sources, errors, rtol=rtol) for invariant in discovery.identities
    )
    return InvariantAssessment(discovery, checks)
