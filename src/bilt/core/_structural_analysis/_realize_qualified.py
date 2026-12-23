"""Realise qualified linear plans using the existing primitive and linear compilers."""

import dataclasses
import typing

from bilt._backend._callable import BackendCallable
from bilt.core._errors import BiltAnalysisError
from bilt.core._port import mangle_name
from bilt.core._structural_analysis._linear_block import BiltLinearBlockError
from bilt.core._structural_analysis._plan import PlanStep
from bilt.core._structural_analysis._qualified_block import QualifiedBlock, QualifiedPlan, QualifiedStep
from bilt.core._structural_analysis._realize import (
    RealizationFailure,
    _operation_to_callable,
    _output_domain,
    _realize_ordered_case,
    _solution_name,
)
from bilt.core._structural_analysis._realize_block import realize_coupled_block
from bilt.core._tensors._errors import BiltSymbolicLoweringError, BiltTensorDomainError

if typing.TYPE_CHECKING:
    from bilt._backend import Backend, BackendCase
    from bilt._native import _RealizedStage
    from bilt.symbolic._domains import Domain


@dataclasses.dataclass(frozen=True)
class QualifiedRealizationFailure:
    """A rejected primitive direction or complete qualified block formulation."""

    failed: QualifiedStep | QualifiedBlock
    cause: Exception


type QualifiedFailureKey = tuple[QualifiedBlock, frozenset[tuple[str, Domain]]]


def realize_qualified_plan(
    plan: QualifiedPlan,
    backend: Backend,
    block_failures: dict[QualifiedFailureKey, QualifiedRealizationFailure],
    *,
    allow_nonlinear: bool = False,
) -> BackendCase | QualifiedRealizationFailure:
    """Keep block rejections request-local and preserve qualified step identity."""
    reserved: set[str] | None = None

    def compile_block(index: int, domains: dict[str, Domain]) -> _RealizedStage | QualifiedRealizationFailure:
        nonlocal reserved
        block = plan.blocks[index]
        if isinstance(block, QualifiedStep):
            result = _realize_step(block, backend, domains)
            if isinstance(result, QualifiedRealizationFailure):
                return result
            return (result,), {block.output: _output_domain(result, block.output)}

        key = block, frozenset((name, domains[name]) for name in block.inputs)
        if key in block_failures:
            return block_failures[key]
        if reserved is None:
            reserved = set(map(mangle_name, plan.outputs | plan.request.input_domains.keys()))
        name = _solution_name(f"__bilt_qualified_solution_{index}", reserved)
        try:
            callables = realize_coupled_block(
                block, backend, domains, solution_name=name, allow_nonlinear=allow_nonlinear
            )
        except (BiltLinearBlockError, BiltSymbolicLoweringError, BiltTensorDomainError) as error:
            sources = ", ".join(row.label for row in block.rows)
            cause = BiltLinearBlockError(f"Qualified block from [{sources}] was rejected: {error}")
            cause.__cause__ = error
            failure = QualifiedRealizationFailure(block, cause)
            block_failures[key] = failure
            return failure

        resolved = {
            output: _output_domain(callable_, output)
            for output, callable_ in zip(block.unknowns, callables[1:], strict=True)
        }
        return callables, resolved

    return _realize_ordered_case(plan.request, len(plan.blocks), compile_block)


def _realize_step(
    step: QualifiedStep, backend: Backend, domains: dict[str, Domain]
) -> BackendCallable | QualifiedRealizationFailure:
    local_domains = {
        name: domains[step.prefix + name] for name in step.source.__bilt_parameters__ if step.prefix + name in domains
    }
    result = _operation_to_callable(
        PlanStep(step.source, step.output[len(step.prefix) :]), backend, symbol_domains=local_domains
    )
    if isinstance(result, RealizationFailure):
        cause = BiltAnalysisError(
            f"Cannot realise {step.output!r} using {step.prefix + step.source.__bilt_name__!r}: {result.cause}"
        )
        cause.__cause__ = result.cause
        return QualifiedRealizationFailure(step, cause)
    names = {mangle_name(name): mangle_name(step.prefix + name) for name in step.source.__bilt_parameters__}
    parent_to_local = {names[name]: name for name in result.parameters}

    def evaluate(*args: object, **kwargs: object) -> object:
        return result.callable(*args, **{parent_to_local[name]: value for name, value in kwargs.items()})

    return BackendCallable(
        name=mangle_name(step.output),
        parameters=tuple(names[name] for name in result.parameters),
        callable=evaluate,
        output_domain=result.output_domain,
    )
