"""Paired acausal network benchmark for issue #602 (Linux, Python backend)."""

# ruff: noqa: INP001 - standalone benchmark, not an installed package

import argparse
import json
import os
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Annotated

import numpy as np

from bilt import (
    PYTHON_BACKEND,
    Domain,
    Implementation,
    Interface,
    Quantity,
    QuantityTensor,
    axis,
    domain,
    equation,
    field,
    system,
    tensor,
)
from bilt.errors import BiltAnalysisError, BiltIsolationError
from bilt.units import ampere, ohm, volt
from bilt.units.dimensions import CURRENT, RESISTANCE, VOLTAGE

BRANCH = axis("branch")
Current = Annotated[Quantity, CURRENT]
Voltage = Annotated[Quantity, VOLTAGE]
Resistance = Annotated[Quantity, RESISTANCE]
SharedCurrent = Annotated[Quantity, CURRENT, Domain.scalar()]
SharedVoltage = Annotated[Quantity, VOLTAGE, Domain.scalar()]
BranchCurrent = Annotated[QuantityTensor, CURRENT, domain(BRANCH)]
BranchResistance = Annotated[QuantityTensor, RESISTANCE, domain(BRANCH)]
R = 100.0
V = 10.0
SIZES = (10, 100, 1000, 10000)
ROUNDS = 3
WARM_REPEATS = 5
TIMEOUT = 90


@system
class ScalarBank(metaclass=Interface):
    """A resistor or a parallel bank, with ordinary equation-connected ports."""

    voltage: Voltage = field()
    current: Current = field()
    branch_resistance: Resistance = field()


@equation
def leaf(voltage: Voltage, current: Current, branch_resistance: Resistance) -> bool:
    """Ohm's law for a single resistor."""
    return voltage == current * branch_resistance


@equation
def left_voltage(voltage: Voltage, left: ScalarBank) -> bool:
    """Connect the left positive terminal to the common voltage."""
    return voltage == left.voltage


@equation
def right_voltage(voltage: Voltage, right: ScalarBank) -> bool:
    """Connect the right positive terminal to the common voltage."""
    return voltage == right.voltage


@equation
def left_resistance(branch_resistance: Resistance, left: ScalarBank) -> bool:
    """Propagate the supplied per-branch resistance."""
    return branch_resistance == left.branch_resistance


@equation
def right_resistance(branch_resistance: Resistance, right: ScalarBank) -> bool:
    """Propagate the supplied per-branch resistance."""
    return branch_resistance == right.branch_resistance


@equation
def junction(current: Current, left: ScalarBank, right: ScalarBank) -> bool:
    """Kirchhoff current conservation at the common terminal."""
    return current == left.current + right.current


def scalar_bank(size: int) -> Implementation:
    """Reuse definitions in a balanced tree, preserving every physical leaf."""
    definitions = {1: Implementation(ScalarBank, [leaf])}

    def build(count: int) -> Implementation:
        if count not in definitions:
            left = count // 2
            definitions[count] = Implementation(
                ScalarBank,
                [left_voltage, right_voltage, left_resistance, right_resistance, junction],
                internal_implementations={"left": build(left), "right": build(count - left)},
            )
        return definitions[count]

    return build(size)


@system
class TensorBank(metaclass=Interface):
    """The same network with one named branch axis and no explicit children."""

    voltage: Voltage = field()
    current: Current = field()
    branch_current: BranchCurrent = field()
    branch_resistance: BranchResistance = field()


@equation
def branch_law(voltage: SharedVoltage, branch_current: BranchCurrent, branch_resistance: BranchResistance) -> bool:
    """Pointwise Ohm's law, with one common voltage unknown."""
    return voltage == branch_current * branch_resistance


@equation
def aggregate(current: SharedCurrent, branch_current: BranchCurrent) -> bool:
    """Kirchhoff current balance, with one scalar total."""
    return current == branch_current.sum(BRANCH)


def tensor_bank() -> Implementation:
    """Do not replace the inverse with a hand-derived transform."""
    return Implementation(TensorBank, [branch_law, aggregate])


def request_inputs(size: int, layout: str, direction: str, scale: float) -> tuple[dict[str, object], str, float]:
    """Same physical knowns and target in both layouts; reference is analytic."""
    resistance = R * ohm if layout == "ports" else tensor(np.full(size, R), over=BRANCH, unit=ohm)
    voltage = scale * V
    current = size * voltage / R
    if direction == "forward":
        return {"branch_resistance": resistance, "voltage": voltage * volt}, "current", current
    return {"branch_resistance": resistance, "current": current * ampere}, "voltage", voltage


def validate(value: object, direction: str, expected: float) -> None:
    """Check scalar shape, physical unit and independent reference outside timing."""
    unit = ampere if direction == "forward" else volt
    if not isinstance(value, Quantity) or isinstance(value, QuantityTensor):
        message = f"Expected scalar quantity; received {type(value)}"
        raise AssertionError(message)
    if value.unit != unit:
        message = f"Expected {unit}; received {value.unit}"
        raise AssertionError(message)
    np.testing.assert_allclose(float(value.value), expected, rtol=1e-9, atol=1e-10)


def elapsed_ms(start: int) -> float:
    """Convert monotonic nanoseconds to milliseconds."""
    return (time.perf_counter_ns() - start) / 1e6


def measure(size: int, layout: str, direction: str) -> dict[str, object]:
    """Measure fresh construction, cold evaluation, and warm varying-input requests."""
    builds = []
    cold = []
    warm = []
    checked = 0
    for _ in range(ROUNDS):
        start = time.perf_counter_ns()
        model = scalar_bank(size) if layout == "ports" else tensor_bank()
        builds.append(elapsed_ms(start))
        inputs, output, expected = request_inputs(size, layout, direction, 1.0)
        start = time.perf_counter_ns()
        result = model.evaluate(inputs, output, PYTHON_BACKEND)
        cold.append(elapsed_ms(start))
        validate(result, direction, expected)
        checked += 1
        for index in range(WARM_REPEATS):
            inputs, output, expected = request_inputs(size, layout, direction, 1.0 + 0.01 * (index + 1))
            start = time.perf_counter_ns()
            result = model.evaluate(inputs, output, PYTHON_BACKEND)
            warm.append(elapsed_ms(start))
            validate(result, direction, expected)
            checked += 1
    return {
        "status": "success",
        "checked": checked,
        "build_ms": builds,
        "cold_ms": cold,
        "warm_ms": warm,
        "build_median_ms": statistics.median(builds),
        "cold_median_ms": statistics.median(cold),
        "warm_median_ms": statistics.median(warm),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


def worker(size: int, layout: str, direction: str) -> dict[str, object]:
    """Keep analysis rejection distinct from wrong results or runtime failures."""
    try:
        return measure(size, layout, direction)
    except (BiltAnalysisError, BiltIsolationError) as error:
        return {"status": "analysis_rejected", "error_type": type(error).__name__, "error": str(error)}


def run_case(size: int, layout: str, direction: str) -> dict[str, object]:
    """Run each case in its own bounded process; no timed comparison for rejection."""
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", str(size), layout, direction]
    case: dict[str, object] = {"size": size, "layout": layout, "direction": direction}
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=TIMEOUT, check=False)  # noqa: S603
    except subprocess.TimeoutExpired:
        return case | {"status": "timeout"}
    if completed.returncode:
        return case | {"status": "error", "stderr": completed.stderr[-8000:], "stdout": completed.stdout[-2000:]}
    return case | json.loads(completed.stdout)


def main() -> None:
    """Run cases sequentially on the same runner and save every outcome."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", nargs=3)
    parser.add_argument("--output", type=Path, default=Path("network-representation.json"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.worker:
        size, layout, direction = args.worker
        sys.stdout.write(json.dumps(worker(int(size), layout, direction)) + "\n")
        return

    rows = []
    sizes = SIZES[:1] if args.smoke else SIZES
    for size in sizes:
        for direction in ("forward", "inverse"):
            # Alternate layout ordering by direction to limit systematic drift.
            layouts = ("ports", "tensor") if direction == "forward" else ("tensor", "ports")
            for layout in layouts:
                row = run_case(size, layout, direction)
                rows.append(row)
                sys.stdout.write(json.dumps(row) + "\n")
                sys.stdout.flush()
    report = {
        "python": sys.version,
        "hash_seed": os.environ.get("PYTHONHASHSEED"),
        "rounds": ROUNDS,
        "warm_repeats": WARM_REPEATS,
        "timeout_seconds": TIMEOUT,
        "cases": rows,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if any(row["status"] == "error" for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
