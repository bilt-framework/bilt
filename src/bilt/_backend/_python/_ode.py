"""SciPy adapter for compiled instantaneous initial-value regions."""

import math
import typing

import numpy as np

from bilt.core._errors import BiltEvaluationError

if typing.TYPE_CHECKING:
    from bilt._backend._callable import BackendCallable


def _scalar(value: object) -> float:
    array = np.asarray(value)
    if array.ndim != 0 or array.dtype.kind not in "iuf":
        msg = "ODE instantaneous values must be real scalars."
        raise BiltEvaluationError(msg)
    number = float(array.item())
    if not math.isfinite(number):
        msg = "ODE instantaneous values must be finite."
        raise BiltEvaluationError(msg)
    return number


def _same_coordinate(first: float, second: float) -> bool:
    """Admit at most one representable step of roundoff."""
    return first == second or abs(first - second) <= max(math.ulp(first), math.ulp(second))


def solve_ode(
    rhs: BackendCallable,
    initial: BackendCallable,
    states: tuple[str, ...],
    coordinate: str,
    names: tuple[str, ...],
    *args: object,
) -> np.ndarray:
    """Integrate bare coherent arrays; instance state and units remain outside."""
    inputs = dict(zip(names, args, strict=True))
    coordinate_values = np.asarray(inputs.pop(coordinate))
    if coordinate_values.dtype.kind not in "iuf":
        msg = "ODE coordinates must be real."
        raise BiltEvaluationError(msg)
    times = np.asarray(coordinate_values, dtype=float)
    if times.ndim != 1 or not times.size or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        msg = "ODE output coordinates must be a nonempty, finite, strictly increasing vector."
        raise BiltEvaluationError(msg)
    parameters = {name: _scalar(value) for name, value in inputs.items()}
    initial_values = tuple(map(_scalar, initial.evaluate_outputs(parameters).values()))
    count = len(states)
    locations = initial_values[count:]
    start = locations[0]
    if any(not _same_coordinate(location, start) for location in locations):
        msg = "All ODE states must share the same initial coordinate."
        raise BiltEvaluationError(msg)
    if times[0] < start:
        if not _same_coordinate(float(times[0]), start):
            msg = "ODE output coordinates must not precede the initial coordinate."
            raise BiltEvaluationError(msg)
        # Start at the requested point; avoid an out-of-range t_eval.
        start = float(times[0])
    y0 = np.asarray(initial_values[:count])

    def evaluate_rhs(time: float, values: np.ndarray) -> np.ndarray:
        boundary = parameters | {coordinate: time} | dict(zip(states, values, strict=True))
        return np.asarray(tuple(map(_scalar, rhs.evaluate_outputs(boundary).values())))

    if times[-1] == start:
        return y0[:, None]

    try:
        from scipy.integrate import solve_ivp  # noqa: PLC0415
    except ImportError as error:
        msg = "ODE evaluation requires SciPy; install bilt[ode]."
        raise ImportError(msg) from error

    solution = solve_ivp(evaluate_rhs, (start, float(times[-1])), y0, t_eval=times, rtol=1e-8, atol=1e-10)
    if not solution.success or solution.y.shape != (count, len(times)) or not np.isfinite(solution.y).all():
        msg = f"ODE integration failed or returned invalid trajectories: {solution.message}"
        raise BiltEvaluationError(msg)
    return solution.y
