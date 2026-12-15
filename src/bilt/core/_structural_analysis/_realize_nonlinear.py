"""Compile original scalar equation sides through the existing backend."""

import ast
import operator
import typing

from bilt._backend._callable import BackendCallable
from bilt._backend._errors import BiltBackendError
from bilt._backend._nonlinear_solve import solve_nonlinear
from bilt._backend._python._backend import PythonBackend
from bilt.core._evaluation_context import current_evaluation
from bilt.core._port import mangle_name
from bilt.core._structural_analysis._linear_operator_lowering import expression_ast
from bilt.core._structural_analysis._nonlinear_block import BiltNonlinearBlockError, extract_nonlinear_block
from bilt.core._tensors._expression_lowering import lower_expression
from bilt.symbolic._domains import Domain
from bilt.symbolic._expressions import Expr

if typing.TYPE_CHECKING:
    from bilt._backend import Backend
    from bilt.core._structural_analysis._plan import PlanBlock


def realize_nonlinear_block(
    block: PlanBlock, backend: Backend, known: dict[str, Domain], *, solution_name: str
) -> tuple[BackendCallable, ...]:
    """Realise a joint solve once and project its outputs for downstream steps."""
    if not isinstance(backend, PythonBackend):
        message = "Nonlinear prototype requires the Python backend."
        raise BiltNonlinearBlockError(message)
    nonlinear = extract_nonlinear_block(block)
    scalar = Domain.scalar()
    if any(known[name] != scalar for name in nonlinear.inputs):
        message = "Nonlinear prototype requires scalar inputs."
        raise BiltNonlinearBlockError(message)
    domains = dict.fromkeys((*nonlinear.unknowns, *nonlinear.inputs), scalar)
    parameters = tuple(map(mangle_name, domains))

    class Names(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.Name:
            node.id = mangle_name(node.id)
            return node

    rows: list[typing.Callable[..., object]] = []
    try:
        for index, row in enumerate(nonlinear.rows):
            expressions: list[ast.expr] = []
            for side in row:
                lowered = lower_expression(
                    Expr(side), symbol_domains=domains, canonical_order=current_evaluation().canonical_order
                )
                if lowered.domain != scalar:
                    message = "Nonlinear prototype requires scalar residual rows."
                    raise BiltNonlinearBlockError(message)
                expressions.append(typing.cast("ast.expr", Names().visit(expression_ast(lowered.tree))))
            function = ast.FunctionDef(
                name=f"{solution_name}_row_{index}",
                args=ast.arguments(
                    posonlyargs=[],
                    args=[ast.arg(arg=name) for name in parameters],
                    kwonlyargs=[],
                    kw_defaults=[],
                    defaults=[],
                ),
                body=[ast.Return(value=ast.Tuple(elts=expressions, ctx=ast.Load()))],
                decorator_list=[],
            )
            rows.append(backend.transpile(function).callable)
    except BiltBackendError as error:
        message = "Could not compile nonlinear residual rows."
        raise BiltNonlinearBlockError(message) from error

    def solve(*values: object) -> tuple[float, ...]:
        return solve_nonlinear(tuple(rows), values, len(nonlinear.unknowns))

    joint = BackendCallable(solution_name, tuple(map(mangle_name, nonlinear.inputs)), solve)
    return (
        joint,
        *(
            BackendCallable(mangle_name(name), (solution_name,), operator.itemgetter(index), output_domain=scalar)
            for index, name in enumerate(nonlinear.unknowns)
        ),
    )
