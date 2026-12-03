"""Experimental scalar equation audit using Bilt's normal evaluation and compilation paths."""

import dataclasses
import math
import typing

from bilt._backend._python import PYTHON_BACKEND
from bilt._base_error import BiltError
from bilt.core._equation import BasicEquation
from bilt.core._errors import BiltAnalysisError
from bilt.core._system._input_validation import validate_inputs
from bilt.core._system._lowering_and_lifting import lower_inputs
from bilt.core._tensors._expression_lowering import lower_expression
from bilt.core._to_ast import tree_to_functiondef
from bilt.symbolic._domains import Domain
from bilt.symbolic._expressions import Expr
from bilt.units._quantities import _Quantity

if typing.TYPE_CHECKING:
    from collections.abc import Mapping

    from bilt._backend import Backend
    from bilt.core._system._implementation import Implementation
    from bilt.symbolic._tree import Tree


@dataclasses.dataclass(frozen=True)
class EquationCheck:
    """Residual in coherent units and provenance of one original equation."""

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


def _evaluate_side(tree: Tree, values: dict[str, object], backend: Backend) -> float:
    """Compile a scalar expression with the same lowering as ordinary Bilt equations."""
    scalar = Domain.scalar()
    lowered = lower_expression(Expr(tree), symbol_domains=dict.fromkeys(values, scalar), canonical_order=scalar)
    if not lowered.domain.is_scalar:
        message = "Only scalar residuals are supported."
        raise ValueError(message)
    name = "_audit_side"
    while name in values:
        name += "_"
    definition = tree_to_functiondef(lowered.tree, name=name, parameter_order=tuple(values))
    result = backend.transpile(definition).evaluate(values)
    return float(typing.cast("typing.SupportsFloat", result))


def _retrieve_missing(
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


def _check_equation(  # noqa: PLR0913
    equation: BasicEquation,
    implementation: Implementation,
    present: dict[str, object],
    supplied: set[str],
    errors: dict[str, str],
    *,
    backend: Backend,
    atol: float,
    rtol: float,
) -> EquationCheck:
    name = equation.__bilt_name__
    required = set(equation.__bilt_parameters__)
    independent = required <= supplied
    tree = equation.__bilt_equation_tree__
    if equation.__bilt_sub_systems__ or not tree.is_equality:
        return EquationCheck(name, "unavailable", None, independent, "Not a direct equality.")
    if missing := required - present.keys():
        reason = "; ".join(f"{port}: {errors.get(port, 'Missing value.')}" for port in sorted(missing))
        return EquationCheck(name, "unavailable", None, independent, reason)

    values = {port: present[port] for port in equation.__bilt_parameters__}
    if not all(isinstance(value, (int, float, _Quantity)) for value in values.values()):
        return EquationCheck(name, "unavailable", None, independent, "Only scalar numbers or quantities are supported.")
    try:
        validate_inputs(name, implementation._port_declarations, values)  # noqa: SLF001
        lowered = lower_inputs(values)
        left = _evaluate_side(tree.left, lowered, backend)
        right = _evaluate_side(tree.right, lowered, backend)
        residual = left - right
        scale = max(abs(left), abs(right))
        if not math.isfinite(residual) or not math.isfinite(scale):
            return EquationCheck(name, "unavailable", None, independent, "Non-finite residual.")
    except (BiltError, ArithmeticError, ValueError, TypeError, KeyError, NotImplementedError) as exc:
        return EquationCheck(name, "unavailable", None, independent, str(exc))
    satisfied = abs(residual) <= atol + rtol * scale
    return EquationCheck(name, "satisfied" if satisfied else "violated", residual, independent)


def audit_equations(  # noqa: PLR0913
    implementation: Implementation,
    inputs: Mapping[str, object],
    output: str,
    *,
    observations: Mapping[str, object] | None = None,
    backend: Backend = PYTHON_BACKEND,
    atol: float = 1e-9,
    rtol: float = 1e-9,
) -> AuditReport:
    """Evaluate one output and audit direct scalar equalities in coherent units.

    Absolute tolerances and residuals use Bilt's coherent units. Observations
    affect the audit only, never planning or solver evaluation. Tensor values
    and child equations are not audited by this prototype.
    """
    if not math.isfinite(atol) or not math.isfinite(rtol) or atol < 0 or rtol < 0:
        message = "Tolerances must be finite and nonnegative."
        raise ValueError(message)
    observed = dict(observations or {})
    overlap = set(observed) & set(inputs)
    if overlap:
        message = f"Observations duplicate solver inputs: {sorted(overlap)}."
        raise ValueError(message)

    original = dict(inputs)
    values = original | implementation._evaluate_with_intermediates(original, output, backend)  # noqa: SLF001
    result = values[output]
    equations = tuple(
        constituent
        for constituent in implementation._components.values()  # noqa: SLF001
        if isinstance(constituent, BasicEquation)
    )
    targets = tuple(
        sorted(
            {
                port
                for equation in equations
                if equation.__bilt_equation_tree__.is_equality and not equation.__bilt_sub_systems__
                for port in equation.__bilt_parameters__
            }
            - values.keys()
            - observed.keys()
        )
    )
    errors = _retrieve_missing(implementation, original, values, targets, backend)
    present = values | observed
    supplied = set(original) | set(observed)
    checks = tuple(
        _check_equation(equation, implementation, present, supplied, errors, backend=backend, atol=atol, rtol=rtol)
        for equation in equations
    )
    return AuditReport(result, present, checks)
