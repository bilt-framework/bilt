"""Extend ordinary scalar evaluations only to assess related conservation identities."""

import dataclasses
import math
import time
import typing

from bilt._backend._python import PYTHON_BACKEND

from ._evaluation import lower_scalar_values, retrieve_missing
from ._invariant_evaluation import assess_polynomial_values
from ._plan_conservation import _references

if typing.TYPE_CHECKING:
    from collections.abc import Mapping

    from bilt._backend import Backend
    from bilt.core._system._implementation import Implementation
    from bilt.symbolic._algebra._polynomial import Polynomial
    from bilt.units import Dimension

    from ._evaluation import ValueSource
    from ._invariant_evaluation import PolynomialAssessment


@dataclasses.dataclass(frozen=True, slots=True)
class ConservationAuditCheck:
    """One selected implementation identity and its operating-point assessment."""

    dimension: Dimension
    residual: Polynomial
    origin: str
    source_equations: frozenset[str]
    original_missing_ports: frozenset[str]
    assessment: PolynomialAssessment


@dataclasses.dataclass(frozen=True, slots=True)
class ConservationAuditReport:
    """The unchanged original result, extra values and numerical conservation checks."""

    output: str
    result: object
    original_values: dict[str, object]
    audit_targets: tuple[str, ...]
    additional_values: dict[str, object]
    unavailable: dict[str, str]
    checks: tuple[ConservationAuditCheck, ...]
    unrelated_identities: int
    skipped_equations: dict[str, str]
    original_seconds: float
    extension_seconds: float


def _required(polynomial: Polynomial) -> frozenset[str]:
    return frozenset(port for term in polynomial.coefficients for port in term)


def audit_plan_conservation(  # noqa: PLR0913
    implementation: Implementation,
    inputs: Mapping[str, object],
    output: str,
    *,
    observations: Mapping[str, object] | None = None,
    backend: Backend = PYTHON_BACKEND,
    rtol: float = 1e-9,
) -> ConservationAuditReport:
    """Evaluate the original request, then audit directly related scalar identities.

    Related means an identity contains the requested output or a port actually
    computed by its original evaluation. Merely sharing a supplied input does
    not trigger a wider audit, and extra audit computations do not recursively
    select more identities. Explicit observations are assessment-only.

    Use the ordinary joint/individual intermediate reuse path for missing
    quantities, always with the original structural inputs. Never replace
    the original result, enforce equations, or turn a model-computed zero into
    an independent physical validation claim. An unavailable audit target does
    not invalidate a successful original request. Timings measure original
    evaluation and extension respectively, excluding symbolic discovery and
    numerical residual assessment.
    """
    if not math.isfinite(rtol) or rtol < 0:
        message = "Relative tolerance must be finite and nonnegative."
        raise ValueError(message)
    supplied = dict(inputs)
    observed = dict(observations or {})
    if overlap := supplied.keys() & observed.keys():
        message = f"Observations duplicate solver inputs: {sorted(overlap)}."
        raise ValueError(message)
    lower_scalar_values(implementation, "conservation audit", supplied)
    start = time.perf_counter()
    initial = implementation._evaluate_with_intermediates(supplied, output, backend)  # noqa: SLF001
    original_seconds = time.perf_counter() - start
    lower_scalar_values(implementation, "conservation audit result", {output: initial[output]})
    original = supplied | initial
    original_values = {name: value for name, value in initial.items() if name not in supplied}
    references, skipped = _references(implementation)
    focus = {output} | original_values.keys()
    selected = tuple(reference for reference in references if _required(reference.residual) & focus)
    required = {port for reference in selected for port in _required(reference.residual)}
    targets = tuple(sorted(required - original.keys() - observed.keys()))

    values = dict(original)
    start = time.perf_counter()
    errors = retrieve_missing(implementation, supplied, values, targets, backend, recover_execution_errors=True)
    extension_seconds = time.perf_counter() - start
    additional = {name: value for name, value in values.items() if name not in original}
    present = values | original | observed
    sources: dict[str, ValueSource] = dict.fromkeys(present, "computed")
    for port in supplied:
        sources[port] = "input"
    for port in observed:
        sources[port] = "observation"
    checks = tuple(
        ConservationAuditCheck(
            reference.dimension,
            reference.residual,
            reference.origin,
            reference.sources,
            _required(reference.residual) - original.keys(),
            assess_polynomial_values(
                implementation, reference.residual, reference.dimension, present, sources, errors, rtol=rtol
            ),
        )
        for reference in selected
    )
    return ConservationAuditReport(
        output,
        original[output],
        original_values,
        targets,
        additional,
        errors,
        checks,
        len(references) - len(selected),
        skipped,
        original_seconds,
        extension_seconds,
    )
