"""Shared scalar diagnostics over Bilt's existing evaluation and lowering paths."""

import math
from typing import TYPE_CHECKING

from bilt.core._errors import BiltAnalysisError
from bilt.core._system._input_validation import validate_inputs
from bilt.core._system._lowering_and_lifting import lower_inputs
from bilt.units._quantities import _Quantity

if TYPE_CHECKING:
    from bilt._backend import Backend
    from bilt.core._system._implementation import Implementation


def retrieve_missing(
    implementation: Implementation,
    inputs: dict[str, object],
    values: dict[str, object],
    targets: tuple[str, ...],
    backend: Backend,
) -> dict[str, str]:
    """Use joint planning first, then isolate unavailable targets if necessary."""
    errors: dict[str, str] = {}
    if not targets:
        return errors
    cached = {key: val for key, val in values.items() if key not in inputs}
    try:
        values.update(
            implementation._evaluate_many_with_intermediates(inputs, targets, backend, cached=cached)  # noqa: SLF001
        )
    except BiltAnalysisError:
        for port in targets:
            if port in values:
                continue
            try:
                values.update(
                    implementation._evaluate_with_intermediates(  # noqa: SLF001
                        inputs, port, backend, cached={key: val for key, val in values.items() if key not in inputs}
                    )
                )
            except BiltAnalysisError as exc:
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
