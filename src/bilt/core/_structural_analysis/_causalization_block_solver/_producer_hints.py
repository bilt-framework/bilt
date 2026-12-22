"""Infer structural producer directions and project preferred child input boundaries."""

__all__ = ["infer_producers", "preferred_child_boundaries"]

import typing

from bilt._native import NativeProducerHints, project_child_boundaries
from bilt.core._equation import BasicEquation
from bilt.core._errors import BiltAnalysisError
from bilt.core._structural_analysis._block_classification import classify_coupled_block
from bilt.core._structural_analysis._plan import PlanBlock, PlanStep
from bilt.core._structural_analysis._qualified_block import QualifiedBlock, QualifiedEquation
from bilt.core._sub_system import SubSystemConstituent

if typing.TYPE_CHECKING:
    from bilt._native import NativeExpandedIncidence
    from bilt.core._structural_analysis._causalization_block_solver._expand_structure import (
        ExpandedConstraint,
        StructuralExpansion,
    )
    from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import (
        FullIncidenceGraph,
    )


def infer_producers(
    expansion: StructuralExpansion,
    incidence: NativeExpandedIncidence | None = None,
    *,
    well_determined: bool = False,
) -> dict[str, ExpandedConstraint]:
    """Infer promising directions from native rows, retaining source identity."""
    forward = expansion.forward_producers() if incidence is None else incidence.forward_producers(well_determined)
    if forward is None:
        return {}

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
        coupled = _coupled_linear_producers(constraints[len(assignments) :], reached)
        if not coupled:
            break
        producers.update(coupled)
        reached.update(coupled)
        forward.accept(list(coupled))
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


def preferred_child_boundaries(
    incidence: FullIncidenceGraph, producers: dict[str, ExpandedConstraint], output: str
) -> dict[str, frozenset[str]]:
    """Project target dependencies onto immediate child ports as route hints."""
    child_ports = {
        child.__bilt_name__: frozenset(child.__bilt_parameters__)
        for child in incidence.constituents
        if isinstance(child, SubSystemConstituent)
    }

    if not child_ports or output not in producers:
        return {}
    names = sorted(
        {output, *producers}
        | {name for row in producers.values() for name in row.attributes}
        | {name for ports in child_ports.values() for name in ports}
    )
    ids = {name: index for index, name in enumerate(names)}
    children = {child: index for index, child in enumerate(child_ports)}
    rows: list[tuple[list[int], int | None] | None] = [None] * len(names)
    for name, source in producers.items():
        owner = children.get(source.path[0]) if source.path else None
        rows[ids[name]] = (sorted(ids[attr] for attr in source.attributes if attr != name), owner)
    ports = [sorted(ids[name] for name in group) for group in child_ports.values()]
    return {
        names[attribute]: frozenset(names[port] for port in boundary)
        for attribute, boundary in project_child_boundaries(rows, ports, ids[output])
    }
