"""Discover candidate linear invariants, then challenge them on unseen operating points."""

import dataclasses
import math
import typing

import numpy as np

from bilt._backend._python import PYTHON_BACKEND
from bilt._base_error import BiltError

from ._evaluation import lower_scalar_values, retrieve_missing

if typing.TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from bilt._backend import Backend
    from bilt.core._system._implementation import Implementation
    from bilt.units import Dimension


@dataclasses.dataclass(frozen=True)
class LinearInvariant:
    """A numerical candidate, not a proof of a conservation law."""

    coefficients: dict[str, float]
    maximum_residual: float
    dimension: str
    maximum_validation_residual: float
    discovery_points: int
    validation_points: int
    discovery_rank: int
    status: typing.Literal["candidate"] = "candidate"


def _port_groups(implementation: Implementation) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Group relative scalar quantity ports by actual dimensionality."""
    groups: dict[Dimension, list[str]] = {}
    for name, declaration in implementation._port_declarations.items():  # noqa: SLF001
        if not declaration.absolute and not declaration.over_a_domain:
            groups.setdefault(declaration.dimensionality, []).append(name)
    return tuple(
        (str(dimension), tuple(sorted(names)))
        for dimension, names in sorted(groups.items(), key=lambda item: str(item[0]))
        if len(names) >= 2  # noqa: PLR2004
    )


def _check_design(
    implementation: Implementation,
    scenarios: Sequence[Mapping[str, object]],
    validation_scenarios: Sequence[Mapping[str, object]],
) -> None:
    """Reject repeated points and inconsistent input sets using coherent values."""
    if len(scenarios) < 3 or len(validation_scenarios) < 2:  # noqa: PLR2004
        message = "Supply at least three discovery and two validation operating points."
        raise ValueError(message)
    input_names = set(scenarios[0])
    seen: set[tuple[tuple[str, float], ...]] = set()
    for scenario in (*scenarios, *validation_scenarios):
        if scenario.keys() != input_names:
            message = "All operating points must use the same input ports."
            raise ValueError(message)
        lowered = lower_scalar_values(implementation, "invariant discovery", dict(scenario))
        signature = tuple(sorted(lowered.items()))
        if signature in seen:
            message = "Discovery and validation operating points must be distinct."
            raise ValueError(message)
        seen.add(signature)


def _sample(
    implementation: Implementation,
    scenarios: Sequence[Mapping[str, object]],
    ports: tuple[str, ...],
    backend: Backend,
) -> list[dict[str, object]]:
    """Evaluate every target jointly per scenario, retaining successful partial results."""
    samples: list[dict[str, object]] = []
    for scenario in scenarios:
        inputs = dict(scenario)
        known = dict(inputs)
        targets = tuple(port for port in ports if port not in known)
        retrieve_missing(implementation, inputs, known, targets, backend)
        samples.append(known)
    return samples


def _matrix(
    implementation: Implementation, samples: Sequence[dict[str, object]], ports: tuple[str, ...]
) -> np.ndarray | None:
    rows: list[list[float]] = []
    for known in samples:
        try:
            lowered = lower_scalar_values(implementation, "invariant discovery", {port: known[port] for port in ports})
        except (BiltError, ValueError, KeyError):
            return None
        rows.append([lowered[port] for port in ports])
    return np.asarray(rows, dtype=float)


def _fit(matrix: np.ndarray, tolerance: float, maximum_terms: int) -> tuple[np.ndarray, int] | None:
    """Fit a unique null direction; do not choose an arbitrary basis of a larger nullspace."""
    scale = np.max(np.abs(matrix), axis=0)
    if np.any(scale == 0):
        return None
    normalised = matrix / scale
    _, singular, vt = np.linalg.svd(normalised, full_matrices=False)
    rank = int(np.sum(singular > tolerance * singular[0]))
    if rank != matrix.shape[1] - 1:
        return None
    coefficients = vt[-1] / scale
    coefficients /= np.max(np.abs(coefficients))
    coefficients[np.abs(coefficients) < tolerance] = 0
    active = np.flatnonzero(coefficients)
    if not 2 <= len(active) <= maximum_terms:  # noqa: PLR2004
        return None
    if np.any(np.ptp(normalised[:, active], axis=0) <= tolerance):
        return None
    if coefficients[active[0]] < 0:
        coefficients *= -1
    return coefficients, rank


def _maximum_residual(matrix: np.ndarray, coefficients: np.ndarray, tolerance: float) -> float | None:
    """Use a rowwise relative backward error, without a unit-dependent absolute floor."""
    residual = np.abs(matrix @ coefficients)
    scale = np.abs(matrix) @ np.abs(coefficients)
    if not np.all(np.isfinite(residual)) or not np.all(np.isfinite(scale)):
        return None
    if np.any(residual > tolerance * scale):
        return None
    return float(np.max(residual))


def _candidate(  # noqa: PLR0913
    dimension: str,
    ports: tuple[str, ...],
    discovery: np.ndarray,
    validation: np.ndarray,
    *,
    tolerance: float,
    maximum_terms: int,
) -> LinearInvariant | None:
    fitted = _fit(discovery, tolerance, maximum_terms)
    if fitted is None:
        return None
    coefficients, rank = fitted
    training_error = _maximum_residual(discovery, coefficients, tolerance)
    validation_error = _maximum_residual(validation, coefficients, tolerance)
    if training_error is None or validation_error is None:
        return None
    return LinearInvariant(
        coefficients={port: float(value) for port, value in zip(ports, coefficients, strict=True) if value != 0},
        maximum_residual=training_error,
        dimension=dimension,
        maximum_validation_residual=validation_error,
        discovery_points=discovery.shape[0],
        validation_points=validation.shape[0],
        discovery_rank=rank,
    )


def discover_linear_invariants(  # noqa: PLR0913
    implementation: Implementation,
    scenarios: Sequence[Mapping[str, object]],
    *,
    validation_scenarios: Sequence[Mapping[str, object]],
    backend: Backend = PYTHON_BACKEND,
    tolerance: float = 1e-9,
    maximum_terms: int = 5,
) -> tuple[LinearInvariant, ...]:
    """Fit on discovery points and test unchanged coefficients on independent points.

    The caller defines the physically admissible sampling domain. Every input
    point must be distinct, and all scenarios use the same input ports. Groups
    need more fitting rows than ports and at least as many validation rows as
    ports. Unavailable groups and non-unique nullspaces are omitted. Passing
    both samples is evidence only, not a proof or a physical conservation test.
    """
    if not math.isfinite(tolerance) or not 0 < tolerance < 1 or maximum_terms < 2:  # noqa: PLR2004
        message = "Tolerance must be between zero and one and maximum_terms at least two."
        raise ValueError(message)
    _check_design(implementation, scenarios, validation_scenarios)
    groups = tuple(
        (dimension, ports)
        for dimension, ports in _port_groups(implementation)
        if len(scenarios) > len(ports) and len(validation_scenarios) >= len(ports)
    )
    targets = tuple(sorted({port for _, ports in groups for port in ports}))
    if not targets:
        return ()
    discovery = _sample(implementation, scenarios, targets, backend)
    validation = _sample(implementation, validation_scenarios, targets, backend)
    candidates: list[LinearInvariant] = []
    for dimension, ports in groups:
        fitted = _matrix(implementation, discovery, ports)
        held_out = _matrix(implementation, validation, ports)
        if fitted is None or held_out is None:
            continue
        candidate = _candidate(dimension, ports, fitted, held_out, tolerance=tolerance, maximum_terms=maximum_terms)
        if candidate is not None:
            candidates.append(candidate)
    return tuple(candidates)
