"""Bounded dense realization of coordinate plans using existing linear operator lowering."""

import ast
import itertools
import math
import typing

import numpy as np

from bilt._backend import LinearSolveBackend
from bilt._backend._errors import BiltLinearSolveError
from bilt._backend._linear_solve import LINEAR_BASIS_INTRINSIC_NAME, LINEAR_SOLVE_INTRINSIC_NAME
from bilt.core._evaluation_context import current_evaluation
from bilt.core._port import mangle_inputs, mangle_name
from bilt.core._structural_analysis._compact_incidence import (
    ResidualCoordinate,
    UnknownCoordinate,
    build_compact_incidence,
)
from bilt.core._structural_analysis._linear_operator import validate_linear_operator
from bilt.core._structural_analysis._linear_operator_lowering import OperatorLowering
from bilt.core._system._coordinate_diagnostics import record_coordinate_assembly
from bilt.core._system._lowering_and_lifting import generate_lifting_plan, lift_output, lower_inputs
from bilt.core._tensors._expression_lowering import lower_expression
from bilt.core._tensors._partial_tensor import PartialTensor
from bilt.core._tensors._tensor_alignment import generate_alignment_plan
from bilt.symbolic._algebra._affine import AffineAnalysisError
from bilt.symbolic._expressions import Expr
from bilt.units._quantities import _Quantity
from bilt.units._units import BASE_UNIT_SYSTEM

if typing.TYPE_CHECKING:
    from collections.abc import Iterator

    from bilt._backend import Backend, BackendCallable
    from bilt.core._port_declaration import PortDeclaration
    from bilt.core._structural_analysis._coordinate_planning import CoordinatePlan
    from bilt.core._system._partial_planning import PartialPlanKey
    from bilt.symbolic._domains import Domain
    from bilt.symbolic._tree import Tree

_MAX_DENSE_EXTENT = 2048


def _shape(domain: Domain) -> tuple[int, ...]:
    registry = current_evaluation().domains
    return tuple(
        registry.size(axis) if axis in domain.axes else 1 for axis in current_evaluation().canonical_order.axes
    )


def _indices(domain: Domain) -> Iterator[tuple[int, ...]]:
    registry = current_evaluation().domains
    return itertools.product(*(range(registry.size(axis)) for axis in domain.axes))


def _function(name: str, parameters: tuple[str, ...], body: list[ast.stmt]) -> ast.FunctionDef:
    function = typing.cast("ast.FunctionDef", ast.parse(f"def {name}({', '.join(parameters)}): pass").body[0])
    function.body = body
    return ast.fix_missing_locations(function)


def _compile_coefficients(
    equations: tuple[Tree, ...],
    unknown: dict[str, Domain],
    known: dict[str, Domain],
    backend: LinearSolveBackend,
) -> BackendCallable:
    canonical = current_evaluation().canonical_order
    registry = current_evaluation().domains
    unknowns = tuple(unknown)
    parameters = tuple(known)
    builder = OperatorLowering(unknowns, parameters, "__bilt_basis", "__bilt_zeros")
    layout = (
        tuple(tuple(i for i, axis in enumerate(canonical.axes) if axis in unknown[name].axes) for name in unknowns),
        (),
        len(canonical.axes),
        tuple(registry.size(axis) for axis in canonical.axes),
    )
    basis = ast.Assign(
        targets=[ast.Name(id=builder.basis_name, ctx=ast.Store())],
        value=ast.Call(
            func=ast.Name(id=LINEAR_BASIS_INTRINSIC_NAME, ctx=ast.Load()),
            args=[ast.Tuple(elts=[], ctx=ast.Load()), ast.parse(repr(layout), mode="eval").body],
            keywords=[],
        ),
    )
    rows: list[ast.expr] = []
    constants: list[ast.expr] = []
    for equation in equations:
        try:
            validate_linear_operator(equation.left, frozenset(unknowns))
            validate_linear_operator(equation.right, frozenset(unknowns))
        except AffineAnalysisError as error:
            msg = "unsupported nonlinear coordinate equation"
            raise BiltLinearSolveError(msg) from error
        left = lower_expression(Expr(equation.left), symbol_domains=known | unknown, canonical_order=canonical)
        right = lower_expression(Expr(equation.right), symbol_domains=known | unknown, canonical_order=canonical)
        lhs, rhs = builder.split(left.tree), builder.split(right.tree)
        rows.append(ast.BinOp(left=lhs.linear, op=ast.Sub(), right=rhs.linear))
        constants.append(ast.BinOp(left=rhs.constant, op=ast.Sub(), right=lhs.constant))
    result = ast.Tuple(
        elts=[ast.Tuple(elts=rows, ctx=ast.Load()), ast.Tuple(elts=constants, ctx=ast.Load())], ctx=ast.Load()
    )
    function = _function(
        "__bilt_coordinate_coefficients",
        tuple(map(mangle_name, parameters)),
        [basis, builder.zeros(), ast.Return(result)],
    )
    return backend.transpile_linear_solve(function)


def _prescribed_values(inputs: dict[str, object]) -> dict[UnknownCoordinate, float]:
    registry = current_evaluation().domains
    result = {}
    for name, value in inputs.items():
        if isinstance(value, PartialTensor):
            for index, magnitude in value.resolve(registry.axis(value.axis)):
                result[UnknownCoordinate(name, (index,))] = (
                    float(magnitude)
                    if value.unit is None
                    else BASE_UNIT_SYSTEM.coherent_value(_Quantity(float(magnitude), value.unit))
                )
    return result


def _check_residual(matrix: np.ndarray, solution: np.ndarray, rhs: np.ndarray) -> None:
    scale = np.abs(matrix) @ np.abs(solution) + np.abs(rhs)
    if not np.all(np.abs(matrix @ solution - rhs) <= 1e-8 + 1e-6 * scale):
        msg = "inconsistent coordinate equations"
        raise BiltLinearSolveError(msg)


def _solve_route(  # noqa: PLR0913, PLR0917
    matrix: np.ndarray,
    rhs: np.ndarray,
    columns: dict[UnknownCoordinate, int],
    rows: dict[ResidualCoordinate, int],
    plan: CoordinatePlan,
    prescribed: dict[UnknownCoordinate, float],
    backend: LinearSolveBackend,
) -> dict[UnknownCoordinate, float]:
    solution = np.zeros(len(columns))
    for coordinate, value in prescribed.items():
        solution[columns[coordinate]] = value
    steps = tuple(step for block in plan.blocks for step in block)
    active = [columns[step.output] for step in steps]
    selected = [rows[step.residual] for step in steps]
    checks = [rows[row] for row in plan.known_only_residuals]
    relevant = selected + checks
    if (
        not np.isfinite(matrix[relevant]).all()
        or not np.isfinite(rhs[relevant]).all()
        or not np.isfinite(solution).all()
    ):
        msg = "coordinate coefficients and prescribed values must be finite"
        raise BiltLinearSolveError(msg)
    omitted = sorted(set(range(len(columns))) - set(active) - {columns[c] for c in prescribed})
    if np.any(matrix[np.ix_(relevant, omitted)]):
        msg = "coordinate route has unresolved dependencies"
        raise BiltLinearSolveError(msg)
    if active:
        coefficients = matrix[np.ix_(selected, active)]
        vector = rhs[selected] - matrix[selected] @ solution
        if np.linalg.matrix_rank(coefficients) < len(active):
            msg = "the coordinate matrix is singular"
            raise BiltLinearSolveError(msg)
        solve = typing.cast(
            "ast.FunctionDef",
            ast.parse(
                f"def __bilt_coordinate_solve(matrix, rhs): return {LINEAR_SOLVE_INTRINSIC_NAME}(matrix, rhs)"
            ).body[0],
        )
        solved = backend.transpile_linear_solve(solve).evaluate({"matrix": coefficients, "rhs": vector})
        solution[active] = np.asarray(solved)
    _check_residual(matrix[relevant], solution, rhs[relevant])
    complete = set(prescribed) | {step.output for step in steps}
    return {coordinate: float(solution[columns[coordinate]]) for coordinate in complete}


def execute_partial_plan(  # noqa: PLR0913, PLR0917
    key: PartialPlanKey,
    plan: CoordinatePlan,
    equations: tuple[Tree, ...],
    inputs: dict[str, object],
    backend: Backend,
    declaration: PortDeclaration | None,
) -> object:
    """Assemble exact coefficients and solve the selected scalar route once."""
    if not isinstance(backend, LinearSolveBackend):
        msg = "selected backend does not support linear solving"
        raise BiltLinearSolveError(msg)
    unknown = dict(sorted(key.unknown_domains))
    known = dict(sorted(key.known_domains))
    incidence = build_compact_incidence(equations, unknown, known)
    row_domains = tuple(residual.domain for residual in incidence.residuals)
    if any(len(domain.axes) > 1 for domain in (*unknown.values(), *known.values(), *row_domains)):
        msg = "coordinate execution supports scalar and one-axis layouts only"
        raise BiltLinearSolveError(msg)
    width = sum(math.prod(_shape(domain)) for domain in unknown.values())
    height = sum(math.prod(_shape(domain)) for domain in row_domains)
    if max(width, height) > _MAX_DENSE_EXTENT or not width or not height:
        msg = f"coordinate dense assembly requires 1 to {_MAX_DENSE_EXTENT} scalar rows and columns"
        raise BiltLinearSolveError(msg)
    matrix, rhs, columns, rows = _assemble(equations, unknown, known, row_domains, inputs, backend, width=width)
    prescribed = _prescribed_values(inputs)
    record_coordinate_assembly(matrix, rhs, columns, rows, prescribed)
    solved = _solve_route(matrix, rhs, columns, rows, plan, prescribed, backend)
    domain = unknown[key.output]
    values = np.asarray([solved[UnknownCoordinate(key.output, indices)] for indices in _indices(domain)])
    return lift_output(values.reshape(_shape(domain)), generate_lifting_plan(domain, declaration))


def _assemble(  # noqa: PLR0913, PLR0917
    equations: tuple[Tree, ...],
    unknown: dict[str, Domain],
    known: dict[str, Domain],
    row_domains: tuple[Domain, ...],
    inputs: dict[str, object],
    backend: Backend,
    *,
    width: int,
) -> tuple[np.ndarray, np.ndarray, dict[UnknownCoordinate, int], dict[ResidualCoordinate, int]]:
    if not isinstance(backend, LinearSolveBackend):
        msg = "selected backend does not support linear solving"
        raise BiltLinearSolveError(msg)
    columns = {
        coordinate: index
        for index, coordinate in enumerate(
            UnknownCoordinate(name, indices) for name, domain in unknown.items() for indices in _indices(domain)
        )
    }
    rows = {
        coordinate: index
        for index, coordinate in enumerate(
            ResidualCoordinate(row, indices) for row, domain in enumerate(row_domains) for indices in _indices(domain)
        )
    }
    full_inputs = {name: inputs[name] for name in known}
    aligned = backend.apply_alignment(lower_inputs(full_inputs), generate_alignment_plan(full_inputs))
    compiled = _compile_coefficients(equations, unknown, known, backend)
    coefficient_rows, constants = typing.cast(
        "tuple[tuple[object, ...], tuple[object, ...]]", compiled.evaluate(mangle_inputs(aligned))
    )
    matrix = np.concatenate(
        [
            np.broadcast_to(np.asarray(row), (*_shape(domain), width)).reshape(math.prod(_shape(domain)), width)
            for row, domain in zip(coefficient_rows, row_domains, strict=True)
        ]
    )
    rhs = np.concatenate(
        [
            np.broadcast_to(np.asarray(value), _shape(domain)).reshape(-1)
            for value, domain in zip(constants, row_domains, strict=True)
        ]
    )
    return matrix, rhs, columns, rows
