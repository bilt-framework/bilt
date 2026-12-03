"""Experimental scalar equation audit using Bilt's normal evaluation plans.

This deliberately does not add the checked equations as solve constraints.
"""

from __future__ import annotations

import dataclasses
import math
import typing

from bilt._backend._python import PYTHON_BACKEND
from bilt.core._equation import BasicEquation
from bilt.core._errors import BiltAnalysisError
from bilt.symbolic._atoms import ADD, INV, MUL, NEG, POW, FloatType, IntType, SymbolType
from bilt.units._errors import BiltUnitsError
from bilt.units._quantities import _Quantity

if typing.TYPE_CHECKING:
    from collections.abc import Mapping

    from bilt._backend import Backend
    from bilt.core._system._implementation import Implementation
    from bilt.symbolic._tree import Tree


@dataclasses.dataclass(frozen=True)
class EquationCheck:
    """Residual and provenance of one original equation."""

    name: str
    status: typing.Literal["satisfied", "violated", "unavailable"]
    residual: float | None
    independent: bool
    reason: str | None = None


@dataclasses.dataclass(frozen=True)
class AuditReport:
    """Evaluation output, additional values and checks."""

    output: object
    values: dict[str, object]
    checks: tuple[EquationCheck, ...]


type _Scalar = int | float | _Quantity


def _as_scalar(value: object) -> _Scalar:
    if isinstance(value, (int, float, _Quantity)):
        return value
    message = "Only scalar numbers or quantities are supported."
    raise ValueError(message)


def _evaluate_leaf(tree: Tree, values: Mapping[str, object]) -> _Scalar:
    if tree.head.atom_type is SymbolType:
        return _as_scalar(values[str(tree.head.value)])
    if tree.head.atom_type in (IntType, FloatType):
        return _as_scalar(tree.head.value)
    message = f"Unsupported literal {tree.head!r}."
    raise ValueError(message)


def _add(left: _Scalar, right: _Scalar) -> _Scalar:
    if isinstance(left, _Quantity) and isinstance(right, _Quantity):
        return left + right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left + right
    message = "Cannot add a scalar number and a quantity."
    raise ValueError(message)


def _multiply(left: _Scalar, right: _Scalar) -> _Scalar:
    if isinstance(left, _Quantity):
        return left * (right if isinstance(right, _Quantity) else float(right))
    if isinstance(right, _Quantity):
        return right * float(left)
    return left * right


def _power(left: _Scalar, right: _Scalar) -> _Scalar:
    if isinstance(left, _Quantity):
        return left**right
    if isinstance(right, _Quantity):
        return float(left) ** right
    return _as_scalar(left**right)


def _evaluate_expr(tree: Tree, values: Mapping[str, object]) -> _Scalar:
    """Evaluate the supported scalar arithmetic subset of a Bilt expression tree."""
    if tree.is_leaf:
        return _evaluate_leaf(tree, values)

    args = tuple(_evaluate_expr(child, values) for child in tree.args)
    if tree.head is ADD:
        result = args[0]
        for value in args[1:]:
            result = _add(result, value)
        return result
    if tree.head is MUL:
        result = args[0]
        for value in args[1:]:
            result = _multiply(result, value)
        return result
    if tree.head is NEG:
        return -args[0]
    if tree.head is INV:
        return 1.0 / args[0]
    if tree.head is POW:
        return _power(args[0], args[1])
    message = f"Unsupported expression operator {tree.head!r}."
    raise ValueError(message)


def _residual(left: object, right: object) -> tuple[float, float]:
    """Return residual and comparison scale in a common unit, for scalar values."""
    if isinstance(left, _Quantity) and isinstance(right, _Quantity):
        right = right.convert_to(left.unit)
        return left.value - right.value, max(abs(left.value), abs(right.value))
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return float(left - right), max(abs(float(left)), abs(float(right)))
    message = "Only scalar numbers or compatible scalar quantities are supported."
    raise ValueError(message)


def audit_equations(  # noqa: C901, PLR0913
    implementation: Implementation,
    inputs: Mapping[str, object],
    output: str,
    *,
    observations: Mapping[str, object] | None = None,
    backend: Backend = PYTHON_BACKEND,
    atol: float = 1e-9,
    rtol: float = 1e-9,
) -> AuditReport:
    """Evaluate one output and check all direct equations in the implementation.

    Missing values are requested through ordinary Bilt evaluation, reusing
    previously computed intermediates. Independent observations affect checking
    only, never the solution. This scalar-only prototype skips child equations,
    transforms, conditionals, tensors and unsupported expression operators.
    """
    if atol < 0 or rtol < 0:
        message = "Tolerances must be nonnegative."
        raise ValueError(message)
    observed = dict(observations or {})
    overlap = set(observed) & set(inputs)
    if overlap:
        message = f"Observations duplicate solver inputs: {sorted(overlap)}."
        raise ValueError(message)

    values = dict(inputs)
    values.update(implementation._evaluate_with_intermediates(dict(inputs), output, backend))  # noqa: SLF001
    result = values[output]
    checks: list[EquationCheck] = []

    for constituent in implementation._components.values():  # noqa: SLF001
        if not isinstance(constituent, BasicEquation):
            continue
        name = constituent.__bilt_name__
        required = set(constituent.__bilt_parameters__)
        missing = sorted(required - values.keys() - observed.keys())
        error: str | None = None
        for port in missing:
            try:
                values.update(
                    implementation._evaluate_with_intermediates(  # noqa: SLF001
                        dict(inputs),
                        port,
                        backend,
                        cached={key: val for key, val in values.items() if key not in inputs},
                    )
                )
            except BiltAnalysisError as exc:
                error = f"Cannot calculate {port}: {exc}"
                break

        present = values | observed
        independent = required <= (inputs.keys() | observed.keys())
        if not required <= present.keys():
            checks.append(EquationCheck(name, "unavailable", None, independent, error or "Missing variables."))
            continue

        tree = constituent.__bilt_equation_tree__
        if not tree.is_equality:
            checks.append(EquationCheck(name, "unavailable", None, independent, "Not a scalar equality."))
            continue
        try:
            residual, scale = _residual(_evaluate_expr(tree.left, present), _evaluate_expr(tree.right, present))
            if not math.isfinite(residual) or not math.isfinite(scale):
                checks.append(EquationCheck(name, "unavailable", None, independent, "Non-finite residual."))
                continue
        except (BiltUnitsError, ValueError, TypeError, KeyError, ZeroDivisionError) as exc:
            checks.append(EquationCheck(name, "unavailable", None, independent, str(exc)))
            continue
        satisfied = abs(residual) <= atol + rtol * scale
        checks.append(EquationCheck(name, "satisfied" if satisfied else "violated", residual, independent))

    return AuditReport(result, values | observed, tuple(checks))
