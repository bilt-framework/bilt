"""Lower a local residual block using normal expression compilation."""

import operator
import typing

import numpy as np

from bilt._backend._base_backend import NonlinearSolveBackend
from bilt._backend._callable import BackendCallable
from bilt._backend._errors import (
    BiltInvalidInitialGuessesError,
    BiltMissingInitialGuessesError,
    BiltNonlinearConvergenceError,
    BiltNonlinearSolveError,
    BiltUnsupportedSolveError,
)
from bilt._solve_options import current_solve_options
from bilt.core._evaluation_context import current_evaluation
from bilt.core._port import mangle_name
from bilt.core._structural_analysis._linear_block import BiltLinearBlockError
from bilt.core._structural_analysis._qualified_block import _qualify_tree
from bilt.core._system._errors import BiltInputDimensionalityError
from bilt.core._system._input_validation import validate_inputs
from bilt.core._system._lowering_and_lifting import lower_inputs
from bilt.core._tensors._expression_lowering import lower_expression
from bilt.core._tensors._partial_tensor import PartialTensor
from bilt.core._tensors._tensors import _TensorBase
from bilt.core._to_ast import tree_to_functiondef
from bilt.symbolic._domains import Domain
from bilt.symbolic._expressions import Expr

if typing.TYPE_CHECKING:
    from bilt._backend import Backend
    from bilt.core._port_declaration import PortDeclaration
    from bilt.core._structural_analysis._nonlinear_block import ResidualBlock
    from bilt.symbolic._tree import Tree


def _scalar_value(name: str, value: object, declarations: dict[str, PortDeclaration]) -> float:
    if isinstance(value, (_TensorBase, PartialTensor)):
        msg = "tensor guesses are not supported for scalar solves"
        raise BiltInvalidInitialGuessesError(name, msg)
    selected = {name: value}
    try:
        validate_inputs("nonlinear solve options", declarations, selected)
    except BiltInputDimensionalityError as error:
        raise BiltInvalidInitialGuessesError(name, str(error)) from error
    try:
        raw = np.asarray(lower_inputs(selected)[name])
        if raw.ndim != 0 or raw.dtype.kind not in "iuf":
            msg = "expected a finite real scalar value"
            raise BiltInvalidInitialGuessesError(name, msg)
        result = float(raw)
        if not np.isfinite(result):
            msg = "expected a finite real scalar value"
            raise BiltInvalidInitialGuessesError(name, msg)
    except (TypeError, ValueError, OverflowError) as error:
        raise BiltInvalidInitialGuessesError(name, str(error)) from error
    return result


def _initial_values(block: ResidualBlock, declarations: dict[str, PortDeclaration]) -> np.ndarray:
    guesses = current_solve_options().initial_guesses
    missing = tuple(name for name in block.unknowns if name not in guesses)
    if missing:
        raise BiltMissingInitialGuessesError(block.unknowns, block.labels, missing)
    return np.asarray([_scalar_value(name, guesses[name], declarations) for name in block.unknowns])


def _option_value(name: str, value: object, declarations: dict[str, PortDeclaration], option: str) -> float:
    try:
        return _scalar_value(name, value, declarations)
    except BiltInvalidInitialGuessesError as error:
        msg = f"invalid {option} for {name!r}: {error.problem}"
        raise BiltNonlinearSolveError(msg) from error


def _scales_and_bounds(
    names: tuple[str, ...], declarations: dict[str, PortDeclaration], initial: np.ndarray
) -> tuple[np.ndarray | None, tuple[np.ndarray, np.ndarray]]:
    options = current_solve_options()
    scales, lower, upper = [], [], []
    for index, name in enumerate(names):
        scale = (
            _option_value(name, options.variable_scales[name], declarations, "variable scale")
            if name in options.variable_scales
            else abs(initial[index]) or 1.0
        )
        if scale <= 0:
            msg = f"variable scale for {name!r} must be positive"
            raise BiltNonlinearSolveError(msg)
        lo, hi = options.bounds.get(name, (None, None))
        lo = -np.inf if lo is None else _option_value(name, lo, declarations, "lower bound")
        hi = np.inf if hi is None else _option_value(name, hi, declarations, "upper bound")
        if lo >= hi:
            msg = f"lower bound must be below upper bound for {name!r}"
            raise BiltNonlinearSolveError(msg)
        if not lo <= initial[index] <= hi:
            msg = "initial guess must be within bounds"
            raise BiltInvalidInitialGuessesError(name, msg)
        scales.append(scale)
        lower.append(lo)
        upper.append(hi)
    explicit_scales = np.asarray(scales) if any(name in options.variable_scales for name in names) else None
    return explicit_scales, (np.asarray(lower), np.asarray(upper))


def realize_nonlinear_block(
    block: ResidualBlock, backend: Backend, known: dict[str, Domain], *, solution_name: str
) -> tuple[BackendCallable, ...]:
    parameters = tuple(sorted({name for row in block.rows for name in row.parameters} - set(block.unknowns)))
    scalar = Domain.scalar()
    domains = {name: known[name] for name in parameters} | dict.fromkeys(block.unknowns, scalar)
    declarations = {
        ".".join((*row.path, name)): declaration
        for row in block.rows
        for name, declaration in row.source.__bilt_port_declarations__.items()
    }
    if any(not domain.is_scalar for domain in domains.values()) or any(
        declaration.over_a_domain or declaration.required_domain for declaration in declarations.values()
    ):
        msg = "Nonlinear solving currently supports scalar declarations and domains only."
        raise BiltLinearBlockError(msg)
    if not isinstance(backend, NonlinearSolveBackend):
        msg = f"{type(backend).__name__} does not support nonlinear blocks for {block.unknowns!r}"
        raise BiltUnsupportedSolveError(msg)

    names = {name: mangle_name(name) for name in domains}
    mangled_domains = {names[name]: domain for name, domain in domains.items()}
    ordered_names = tuple(names[name] for name in parameters + block.unknowns)

    def compile_tree(tree: Tree) -> typing.Callable[..., object]:
        lowered = lower_expression(
            Expr(_qualify_tree(tree, names)),
            symbol_domains=mangled_domains,
            canonical_order=current_evaluation().canonical_order,
        )
        function = tree_to_functiondef(lowered.tree, name=solution_name, parameter_order=ordered_names)
        return backend.transpile(function).callable

    compiled = [compile_tree(side) for row in block.rows for side in row.tree.args]
    jacobian_trees = block.jacobian()
    derivatives = None if jacobian_trees is None else [[compile_tree(tree) for tree in row] for row in jacobian_trees]

    def solve(*values: object) -> np.ndarray:
        initial = _initial_values(block, declarations)
        scales, bounds = _scales_and_bounds(block.unknowns, declarations, initial)

        def sides(trial: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            result = np.asarray([function(*values, *trial) for function in compiled])
            if result.shape != (2 * len(block.unknowns),) or result.dtype.kind not in "iuf":
                msg = "equations must return real scalar values"
                raise BiltNonlinearConvergenceError(msg)
            return result[::2], result[1::2]

        def jacobian(trial: np.ndarray) -> np.ndarray:
            assert derivatives is not None  # noqa: S101
            return np.asarray([[function(*values, *trial) for function in row] for row in derivatives], dtype=float)

        try:
            return backend.solve_nonlinear(
                sides,
                initial,
                jacobian=jacobian if derivatives is not None else None,
                scales=scales,
                bounds=bounds,
                options=current_solve_options(),
            )
        except BiltNonlinearConvergenceError as error:
            msg = f"{error.problem}; equations: {block.labels!r}; unknowns: {block.unknowns!r}"
            raise BiltNonlinearConvergenceError(msg) from error

    return (
        BackendCallable(solution_name, tuple(map(mangle_name, parameters)), solve),
        *(
            BackendCallable(mangle_name(name), (solution_name,), operator.itemgetter(index), scalar)
            for index, name in enumerate(block.unknowns)
        ),
    )
