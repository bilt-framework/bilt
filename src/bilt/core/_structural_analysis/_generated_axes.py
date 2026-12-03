"""Experimental candidate-local planning for axis-generating coupled blocks."""

import dataclasses
import typing

from bilt.core._errors import BiltAnalysisError
from bilt.core._evaluation_context import current_evaluation
from bilt.core._generated_axis import AxisProvenance, generated_axis
from bilt.core._structural_analysis._realize import (
    BlockRealizationFailure,
    GeneratedAxesRequiredError,
    RealizationFailure,
    _check_equation_domains,
    _output_domain,
    _realize_cyclic_with_domains,
    realize_plan,
)

if typing.TYPE_CHECKING:
    from collections.abc import Callable

    from bilt._backend import Backend, BackendCallable, BackendCase
    from bilt.core._structural_analysis._plan import AnalysisPlan, PlanBlock
    from bilt.core._structural_analysis._realize import BlockRealizationKey
    from bilt.symbolic._axes import Axis
    from bilt.symbolic._domains import Domain


type GeneratingStrategy = Callable[[PlanBlock, Backend, dict[str, Domain], str, Axis], tuple[BackendCallable, ...]]
type StrategySelector = Callable[[PlanBlock], GeneratingStrategy | None]


@dataclasses.dataclass(frozen=True)
class GeneratedPlan:
    """A lowered candidate and its additional symbolic axis requirements."""

    case: BackendCase
    canonical_order: Domain
    generated_axes: tuple[Axis, ...]


def realize_generated_plan(
    plan: AnalysisPlan, backend: Backend, select: StrategySelector
) -> GeneratedPlan | RealizationFailure | BlockRealizationFailure:
    """Select generating strategies and reserve their axes before any lowering.

    Reservations and failures are candidate-local. The caller must replay the
    generated axes before executing the case. No runtime bindings are made here.
    """
    discovered: tuple[Axis, ...] = ()
    while True:
        try:
            return _realize_candidate(plan, backend, select, discovered)
        except GeneratedAxesRequiredError as required:
            additional = tuple(axis for axis in required.axes if axis not in discovered)
            if not additional:
                message = "Generated-axis discovery failed to make progress."
                raise BiltAnalysisError(message) from required
            discovered += additional


def _realize_candidate(
    plan: AnalysisPlan, backend: Backend, select: StrategySelector, discovered: tuple[Axis, ...]
) -> GeneratedPlan | RealizationFailure | BlockRealizationFailure:
    """Lower in a fresh scope, restarting if a child introduces a missing axis."""
    with current_evaluation().candidate_scope() as candidate:
        candidate.discover_generated_axes = True
        strategies = {}
        for block in plan.blocks:
            if block.is_cyclic and (strategy := select(block)) is not None:
                axis = generated_axis(
                    AxisProvenance(
                        path=candidate.planning_path,
                        constituents=tuple(sorted(operation.__bilt_name__ for operation in block.operations)),
                        unknowns=tuple(sorted(block.outputs)),
                        inputs=tuple(sorted(block.inputs)),
                    )
                )
                candidate.domains.reserve_axis(axis)
                strategies[block.outputs] = (axis, strategy)
        for axis in discovered:
            candidate.domains.reserve_axis(axis)
        canonical = candidate.canonical_order

        def realize_block(
            block: PlanBlock,
            backend: Backend,
            known: dict[str, Domain],
            name: str,
            failures: dict[BlockRealizationKey, BlockRealizationFailure] | None,
        ) -> tuple[tuple[BackendCallable, ...], dict[str, Domain]] | BlockRealizationFailure:
            selected = strategies.get(block.outputs)
            if selected is None:
                return _realize_cyclic_with_domains(block, backend, known, name, failures)
            return _realize_generated_block(block, backend, known, name, selected)

        case = realize_plan(plan, backend, block_realizer=realize_block)
        if isinstance(case, (RealizationFailure, BlockRealizationFailure)):
            return case
        produced = set(case.generated_axes) | {axis for axis, _ in strategies.values()}
        generated_axes = tuple(axis for axis in canonical.axes if axis in produced)
        if not set(discovered).issubset(produced):
            message = "A child plan changed its generated axes during discovery."
            raise BiltAnalysisError(message)
        return GeneratedPlan(dataclasses.replace(case, generated_axes=generated_axes), canonical, generated_axes)


def _realize_generated_block(
    block: PlanBlock,
    backend: Backend,
    known: dict[str, Domain],
    name: str,
    selected: tuple[Axis, GeneratingStrategy],
) -> tuple[tuple[BackendCallable, ...], dict[str, Domain]] | BlockRealizationFailure:
    axis, strategy = selected
    try:
        for step in block.steps:
            _check_equation_domains(step, known, block.inputs)
        callables = strategy(block, backend, known, name, axis)
        resolved = {
            output: _output_domain(callable_, output)
            for output, callable_ in zip(sorted(block.outputs), callables[1:], strict=True)
        }
        if any(axis not in domain.axes for domain in resolved.values()):
            message = "Every correlated output must include its block's generated axis."
            return BlockRealizationFailure(block, BiltAnalysisError(message))
        for step in block.steps:
            _check_equation_domains(step, known | resolved, block.outputs)
    except BiltAnalysisError as error:
        return BlockRealizationFailure(block, error)
    return callables, resolved
