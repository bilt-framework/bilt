"""Construct an ordered execution plan from candidate assignments."""

__all__ = ["plan_blocks", "plan_blocks_many"]

import typing

from bilt._backend._python._backend import PythonBackend
from bilt.core._structural_analysis._causalization_block_solver._blocks import ordered_blocks
from bilt.core._structural_analysis._causalization_block_solver._dependency_graph import build_dependency_graph
from bilt.core._structural_analysis._causalization_block_solver._errors import BiltExecutionPlanError
from bilt.core._structural_analysis._causalization_block_solver._settle_assignments import (
    settle_assignments,
    settle_assignments_many,
)
from bilt.core._structural_analysis._linear_block import BiltLinearBlockError
from bilt.core._structural_analysis._linear_operator import extract_supported_linear_block
from bilt.core._structural_analysis._nonlinear_block import BiltNonlinearBlockError, extract_nonlinear_block

if typing.TYPE_CHECKING:
    import collections.abc

    from bilt._backend import Backend
    from bilt.core._model_constituent import BiltModelConstituent
    from bilt.core._structural_analysis._causalization_block_solver._settle_assignments import PreferredChildBoundaries
    from bilt.core._structural_analysis._plan import PlanBlock, PlanStep


def plan_blocks(
    assignments: collections.abc.Mapping[str, BiltModelConstituent],
    available: set[str],
    output: str,
    *,
    backend: Backend,
    preferred_boundaries: PreferredChildBoundaries = None,
) -> tuple[PlanBlock, ...]:
    """Select target dependencies and preserve supported ordered blocks."""
    if output in available:
        return ()

    if output not in assignments:
        msg = f"No candidate producer for {output!r}."
        raise BiltExecutionPlanError(msg)

    settled, _ = settle_assignments(
        assignments,
        available,
        backend,
        target=output,
        preferred_boundaries=preferred_boundaries,
    )
    return _plan_settled_blocks(
        settled, available, (output,), joint=False, allow_nonlinear=isinstance(backend, PythonBackend)
    )


def plan_blocks_many(
    assignments: collections.abc.Mapping[str, BiltModelConstituent],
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

    settled, _ = settle_assignments_many(assignments, available, backend, targets=targets)
    return _plan_settled_blocks(settled, available, targets, joint=True)


def _plan_settled_blocks(
    settled: tuple[PlanStep, ...],
    available: set[str],
    targets: tuple[str, ...],
    *,
    joint: bool,
    allow_nonlinear: bool = False,
) -> tuple[PlanBlock, ...]:
    """Select the dependency closure and validate its ordered execution blocks."""
    by_output = {step.output: step for step in settled}
    selected: dict[str, PlanStep] = {}
    pending = list(targets)
    while pending:
        attribute = pending.pop()
        if attribute in available or attribute in selected:
            continue
        step = by_output.get(attribute)
        if step is None:
            route = "joint execution" if joint else "execution"
            msg = f"No supported {route} route for {attribute!r}."
            raise BiltExecutionPlanError(msg)
        selected[attribute] = step
        pending.extend(step.consumed)

    graph, unresolved = build_dependency_graph(tuple(selected.values()), available)
    if unresolved:
        kind = "multi-output execution" if joint else "execution"
        msg = f"Unresolved {kind} dependencies: {unresolved}."
        raise BiltExecutionPlanError(msg)

    blocks = ordered_blocks(graph)
    for block in blocks:
        if block.is_cyclic:
            _validate_coupled_block(block, joint=joint, allow_nonlinear=allow_nonlinear)
    return blocks


def _validate_coupled_block(block: PlanBlock, *, joint: bool, allow_nonlinear: bool) -> None:
    try:
        extract_supported_linear_block(block)
    except BiltLinearBlockError as error:
        if allow_nonlinear:
            try:
                extract_nonlinear_block(block)
            except (BiltNonlinearBlockError, BiltLinearBlockError):
                pass
            else:
                return
        if joint:
            msg = f"Unsupported coupled multi-output block {sorted(block.outputs)!r}: {error}"
        else:
            outputs = ", ".join(sorted(block.outputs))
            msg = (
                f"Execution of coupled blocks is not yet supported for this formulation. "
                f"Required computations: {outputs}. {error}"
            )
        raise BiltExecutionPlanError(msg) from error
