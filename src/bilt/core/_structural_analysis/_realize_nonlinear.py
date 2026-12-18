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
    BiltUnsupportedSolveError,
)
from bilt._solve_options import current_initial_guesses
from bilt.core._evaluation_context import current_evaluation
from bilt.core._structural_analysis._linear_block import BiltLinearBlockError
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


def _initial_values(block: ResidualBlock, declarations: dict[str, PortDeclaration]) -> np.ndarray:
    guesses = current_initial_guesses()
    missing = tuple(name for name in block.unknowns if name not in guesses)
    if missing:
        raise BiltMissingInitialGuessesError(block.unknowns, block.labels, missing)
    initial = []
    for name in block.unknowns:
        if isinstance(guesses[name], (_TensorBase, PartialTensor)):
            msg = "tensor guesses are not supported for scalar solves"
            raise BiltInvalidInitialGuessesError(name, msg)
        selected = {name: guesses[name]}
        try:
            validate_inputs("nonlinear initial guesses", declarations, selected)
        except BiltInputDimensionalityError as error:
            raise BiltInvalidInitialGuessesError(name, str(error)) from error
        try:
            raw = np.asarray(lower_inputs(selected)[name])
            if raw.ndim != 0 or raw.dtype.kind not in "iuf" or not np.isfinite(raw):
                msg = "expected a finite real scalar value"
                raise BiltInvalidInitialGuessesError(name, msg)
            initial.append(float(raw))
        except (TypeError, ValueError, OverflowError) as error:
            raise BiltInvalidInitialGuessesError(name, str(error)) from error
    return np.asarray(initial, dtype=float)


def realize_nonlinear_block(
    block: ResidualBlock, backend: Backend, known: dict[str, Domain], *, solution_name: str
) -> tuple[BackendCallable, ...]:
    parameters = tuple(sorted(block.block.inputs))
    scalar = Domain.scalar()
    domains = {name: known[name] for name in parameters} | dict.fromkeys(block.unknowns, scalar)
    declarations = {
        name: declaration
        for equation in block.equations
        for name, declaration in equation.__bilt_port_declarations__.items()
    }
    if any(not domain.is_scalar for domain in domains.values()) or any(
        declaration.over_a_domain or declaration.required_domain for declaration in declarations.values()
    ):
        msg = "Nonlinear solving currently supports local scalar declarations and domains only."
        raise BiltLinearBlockError(msg)
    if not isinstance(backend, NonlinearSolveBackend):
        msg = f"{type(backend).__name__} does not support nonlinear blocks for {block.unknowns!r}"
        raise BiltUnsupportedSolveError(msg)

    compiled = []
    for equation in block.equations:
        for side in equation.__bilt_equation_tree__.args:
            lowered = lower_expression(
                Expr(side), symbol_domains=domains, canonical_order=current_evaluation().canonical_order
            )
            function = tree_to_functiondef(
                lowered.tree, name=solution_name, parameter_order=parameters + block.unknowns
            )
            compiled.append(backend.transpile(function).callable)

    def solve(*values: object) -> np.ndarray:
        initial = _initial_values(block, declarations)

        def sides(trial: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            result = np.asarray([function(*values, *trial) for function in compiled])
            if result.shape != (2 * len(block.unknowns),) or result.dtype.kind not in "iuf":
                msg = "equations must return real scalar values"
                raise BiltNonlinearConvergenceError(msg)
            return result[::2], result[1::2]

        try:
            return backend.solve_nonlinear(sides, initial)
        except BiltNonlinearConvergenceError as error:
            msg = f"{error.problem}; equations: {block.labels!r}; unknowns: {block.unknowns!r}"
            raise BiltNonlinearConvergenceError(msg) from error

    return (
        BackendCallable(solution_name, parameters, solve),
        *(
            BackendCallable(name, (solution_name,), operator.itemgetter(index), scalar)
            for index, name in enumerate(block.unknowns)
        ),
    )
