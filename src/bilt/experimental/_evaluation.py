"""Shared scalar diagnostics over Bilt's existing evaluation and lowering paths."""

import math
from typing import TYPE_CHECKING, Literal

from bilt._base_error import BiltError
from bilt.core._errors import BiltAnalysisError
from bilt.core._system._input_validation import validate_inputs
from bilt.core._system._lowering_and_lifting import lower_inputs
from bilt.units._quantities import _Quantity

if TYPE_CHECKING:
    from collections.abc import Mapping

    from bilt._backend import Backend
    from bilt.core._system._implementation import Implementation


type ValueSource = Literal["input", "observation", "computed"]


def retrieve_missing(  # noqa: PLR0913
    implementation: Implementation,
    inputs: dict[str, object],
    values: dict[str, object],
    targets: tuple[str, ...],
    backend: Backend,
    *,
    recover_execution_errors: bool = False,
) -> dict[str, str]:
    """Use joint planning first, then isolate unavailable targets if necessary."""
    recoverable = (BiltError, ArithmeticError) if recover_execution_errors else (BiltAnalysisError,)
    errors: dict[str, str] = {}
    if not targets:
        return errors
    cached = {key: val for key, val in values.items() if key not in inputs}
    try:
        values.update(
            implementation._evaluate_many_with_intermediates(inputs, targets, backend, cached=cached)  # noqa: SLF001
        )
    except recoverable:
        for port in targets:
            if port in values:
                continue
            try:
                values.update(
                    implementation._evaluate_with_intermediates(  # noqa: SLF001
                        inputs, port, backend, cached={key: val for key, val in values.items() if key not in inputs}
                    )
                )
            except recoverable as exc:
                errors[port] = str(exc)
    return errors


def lower_scalar_values(implementation: Implementation, name: str, values: dict[str, object]) -> dict[str, float]:
    """Validate and lower finite scalar values into coherent units."""
    if not all(isinstance(value, (int, float, _Quantity)) for value in values.values()):
        message = "Only scalar numbers or quantities are supported."
        raise ValueError(message)
    validate_inputs(name, implementation._port_declarations, values)  # noqa: SLF001
    lowered = lower_inputs(values)
    result: dict[str, float] = {}
    for port, value in lowered.items():
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            message = f"Non-finite or non-scalar value for {port!r}."
            raise ValueError(message)
        result[port] = float(value)
    return result


def collect_operating_values(
    implementation: Implementation,
    inputs: Mapping[str, object],
    required: set[str],
    observations: Mapping[str, object] | None,
    backend: Backend,
) -> tuple[dict[str, object], dict[str, ValueSource], dict[str, str]]:
    """Retrieve required factors without feeding observations into the solver."""
    original = dict(inputs)
    observed = dict(observations or {})
    if overlap := original.keys() & observed.keys():
        message = f"Observations duplicate solver inputs: {sorted(overlap)}."
        raise ValueError(message)
    targets = tuple(sorted(required - original.keys() - observed.keys()))
    values = dict(original)
    errors = retrieve_missing(implementation, original, values, targets, backend)
    sources: dict[str, ValueSource] = dict.fromkeys(values, "computed")
    for port in original:
        sources[port] = "input"
    for port in observed:
        sources[port] = "observation"
    return values | original | observed, sources, errors


def evaluate_scalar_product(factors: tuple[str, ...], values: Mapping[str, float]) -> float:
    """Evaluate a product of coherent scalar magnitudes."""
    value = math.prod((values[port] for port in factors), start=1.0)
    if not math.isfinite(value):
        message = "Non-finite product."
        raise ValueError(message)
    return value
