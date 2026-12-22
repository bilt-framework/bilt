"""Infer structural producer directions and project preferred child input boundaries."""

__all__ = ["infer_producers", "preferred_child_boundaries"]

import typing

from bilt._native import NativeProducerHints
from bilt.core._equation import BasicEquation
from bilt.core._errors import BiltAnalysisError
from bilt.core._structural_analysis._block_classification import classify_coupled_block
from bilt.core._structural_analysis._plan import PlanBlock, PlanStep
from bilt.core._structural_analysis._qualified_block import QualifiedBlock, QualifiedEquation

if typing.TYPE_CHECKING:
    from bilt._native import NativeExpandedIncidence, NativeForwardProducers
    from bilt.core._structural_analysis._causalization_block_solver._expand_structure import (
        ExpandedConstraint,
        StructuralExpansion,
    )


def infer_producers(
    expansion: StructuralExpansion,
    incidence: NativeExpandedIncidence | None = None,
) -> dict[str, ExpandedConstraint]:
    """Infer promising directions from native rows, retaining source identity."""
    forward = expansion.forward_producers() if incidence is None else incidence.forward_producers()
    return {} if forward is None else _infer_producers(expansion, forward)


def preferred_child_boundaries(
    expansion: StructuralExpansion, incidence: NativeExpandedIncidence, output: str
) -> tuple[dict[str, ExpandedConstraint], dict[str, frozenset[str]]]:
    """Return well-determined producers and their preferred immediate child inputs."""
    forward = incidence.forward_producers(well_determined=True)
    producers = _infer_producers(expansion, forward)
    return producers, expansion.preferred_child_boundaries(forward, output)


def _infer_producers(expansion: StructuralExpansion, forward: NativeForwardProducers) -> dict[str, ExpandedConstraint]:
    reached = set(expansion.available)
    producers: dict[str, ExpandedConstraint] = {}
    while True:
        assignments, pending = forward.propagate()
        can_couple = len(pending) > 1
        offsets = [row for _, row in assignments]
        if can_couple:
            offsets.extend(pending)
        constraints = expansion.constraints(offsets)
        for (name, _), constraint in zip(assignments, constraints[: len(assignments)], strict=True):
            producers[name] = constraint
            reached.add(name)
        if not can_couple:
            break
        pending_constraints = constraints[len(assignments) :]
        coupled = _coupled_linear_producers(pending_constraints, reached)
        if not coupled:
            break
        producers.update(coupled)
        reached.update(coupled)
        offsets_by_constraint = {
            id(constraint): row for row, constraint in zip(pending, pending_constraints, strict=True)
        }
        forward.accept([(name, offsets_by_constraint[id(constraint)]) for name, constraint in coupled.items()])
    return producers


def _coupled_linear_producers(
    constraints: tuple[ExpandedConstraint, ...], reached: set[str]
) -> dict[str, ExpandedConstraint]:
    """Prefer ready, supported linear blocks of any size.

    Use a maximum matching and its dependency cycles rather than enumerating
    combinations of equation rows. Try child-local groups before mixed owners.
    These are only preference hints: normal planning still validates execution.
    """
    by_path: dict[tuple[str, ...], list[ExpandedConstraint]] = {}
    for constraint in constraints:
        if isinstance(constraint.operation, BasicEquation) and len(constraint.attributes - reached) > 1:
            by_path.setdefault(constraint.path, []).append(constraint)

    for path in sorted(by_path, key=lambda item: (-len(item), item)):
        preferred = _ready_linear_component(by_path[path], reached)
        if preferred:
            return preferred

    if len(by_path) > 1:
        return _ready_linear_component([row for group in by_path.values() for row in group], reached)
    return {}


def _ready_linear_component(constraints: list[ExpandedConstraint], reached: set[str]) -> dict[str, ExpandedConstraint]:
    """Find a supported dependency closure containing a coupled component."""
    if len(constraints) < 2:  # noqa: PLR2004 - coupled blocks require multiple rows
        return {}

    unresolved = [row.attributes - reached for row in constraints]
    names = sorted({name for row in unresolved for name in row})
    attributes = {name: index for index, name in enumerate(names)}
    hints = NativeProducerHints(len(names), [sorted(attributes[name] for name in row) for row in unresolved])
    while (candidate := hints.next_candidate()) is not None:
        selected = {names[attribute]: constraints[row] for attribute, row in candidate}
        if _supported_linear_component(selected):
            return selected
    return {}


def _supported_linear_component(selected: dict[str, ExpandedConstraint]) -> bool:
    """Validate linearity using the existing local or qualified block machinery."""
    outputs = sorted(selected)
    paths = {row.path for row in selected.values()}
    try:
        if len(paths) == 1:
            path = next(iter(paths))
            prefix = ".".join((*path, "")) if path else ""
            if any(not name.startswith(prefix) for name in outputs):
                return False
            block = PlanBlock(
                steps=tuple(
                    PlanStep(operation=selected[name].operation, output=name[len(prefix) :]) for name in outputs
                ),
                is_cyclic=True,
            )
            classify_coupled_block(block)
        else:
            block = QualifiedBlock(
                rows=tuple(
                    QualifiedEquation(typing.cast("BasicEquation", selected[name].operation), selected[name].path)
                    for name in outputs
                ),
                unknowns=tuple(outputs),
            )
            classify_coupled_block(block)
    except BiltAnalysisError:
        return False
    return True
