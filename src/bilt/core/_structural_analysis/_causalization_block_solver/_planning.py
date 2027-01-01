"""Construct an ordered execution plan from candidate assignments."""

__all__ = ["plan_blocks", "plan_blocks_many", "required_inputs"]

import typing

from bilt.core._structural_analysis._block_classification import classify_coupled_block
from bilt.core._structural_analysis._causalization_block_solver._errors import BiltExecutionPlanError
from bilt.core._structural_analysis._causalization_block_solver._settle_assignments import (
    settled_blocks,
)
from bilt.core._structural_analysis._linear_block import BiltLinearBlockError
from bilt.core._structural_analysis._plan import PlanBlock

if typing.TYPE_CHECKING:
    from bilt._backend import Backend
    from bilt.core._structural_analysis._causalization_block_solver._matching import LocalCandidate
    from bilt.core._structural_analysis._causalization_block_solver._settle_assignments import (
        PlannedBlocks,
        PreferredChildBoundaries,
    )


def plan_blocks(  # noqa: PLR0913
    assignments: LocalCandidate,
    available: set[str],
    output: str,
    *,
    backend: Backend,
    preferred_boundaries: PreferredChildBoundaries = None,
    allow_nonlinear: bool = False,
) -> tuple[PlanBlock, ...]:
    """Select target dependencies and preserve supported ordered blocks."""
    if output in available:
        return ()

    if output not in assignments:
        msg = f"No candidate producer for {output!r}."
        raise BiltExecutionPlanError(msg)

    result, _ = settled_blocks(
        assignments,
        available,
        backend,
        targets=(output,),
        preferred_boundaries=preferred_boundaries,
    )
    return _plan_settled_blocks(result, joint=False, allow_nonlinear=allow_nonlinear)


def required_inputs(
    assignments: LocalCandidate, available: set[str], output: str, *, backend: Backend
) -> frozenset[str]:
    """Validate only the coupled blocks and translate the selected input ranks."""
    if output in available:
        return frozenset({output})
    if output not in assignments:
        msg = f"No candidate producer for {output!r}."
        raise BiltExecutionPlanError(msg)

    result, required = settled_blocks(assignments, available, backend, targets=(output,), inputs_only=True)
    if result != ():
        _plan_settled_blocks(result, joint=False)
    names = assignments.incidence.planning_names
    return frozenset(names[rank] for rank in required)


def plan_blocks_many(
    assignments: LocalCandidate,
    available: set[str],
    outputs: tuple[str, ...],
    *,
    backend: Backend,
) -> tuple[PlanBlock, ...]:
    """Find the joint dependency closure using one matching and settlement."""
    targets = tuple(dict.fromkeys(outputs))
    if any(target not in assignments and target not in available for target in targets):
        msg = f"No candidate producer for multi-output targets {targets!r}."
        raise BiltExecutionPlanError(msg)

    result, _ = settled_blocks(assignments, available, backend, targets=targets)
    return _plan_settled_blocks(result, joint=True)


def _plan_settled_blocks(
    result: PlannedBlocks | str,
    *,
    joint: bool,
    allow_nonlinear: bool = False,
) -> tuple[PlanBlock, ...]:
    """Validate the ordered execution blocks returned by native planning."""
    if isinstance(result, str):
        route = "joint execution" if joint else "execution"
        msg = f"No supported {route} route for {result!r}."
        raise BiltExecutionPlanError(msg)

    blocks = tuple(PlanBlock(steps=steps, is_cyclic=cyclic) for steps, cyclic in result)
    for block in blocks:
        if not block.is_cyclic:
            continue
        try:
            classify_coupled_block(block, allow_nonlinear=allow_nonlinear)
        except BiltLinearBlockError as error:
            if joint:
                msg = f"Unsupported coupled multi-output block {sorted(block.outputs)!r}: {error}"
            else:
                outputs = ", ".join(sorted(block.outputs))
                msg = (
                    f"Execution of coupled blocks is not yet supported for this formulation. "
                    f"Required computations: {outputs}. {error}"
                )
            raise BiltExecutionPlanError(msg) from error
    return blocks
