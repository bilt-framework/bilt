"""Infer structural producer directions and project preferred child input boundaries."""

__all__ = ["infer_producers", "preferred_child_boundaries"]

import typing

import rustworkx as rx

from bilt.core._equation import BasicEquation
from bilt.core._errors import BiltAnalysisError
from bilt.core._structural_analysis._linear_operator import (
    extract_supported_linear_block,
    extract_supported_qualified_block,
)
from bilt.core._structural_analysis._plan import PlanBlock, PlanStep
from bilt.core._structural_analysis._qualified_block import QualifiedBlock, QualifiedEquation
from bilt.core._sub_system import SubSystemConstituent
from bilt.core._transform import BasicTransform

if typing.TYPE_CHECKING:
    from bilt.core._structural_analysis._causalization_block_solver._expand_structure import (
        ExpandedConstraint,
        ExpansionSnapshot,
    )
    from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import (
        FullIncidenceGraph,
    )


def infer_producers(structure: ExpansionSnapshot) -> dict[str, ExpandedConstraint]:
    """Infer promising directions from a complete snapshot, not proof of executability."""
    if not structure.complete:
        return {}
    reached = set(structure.available)
    producers: dict[str, ExpandedConstraint] = {}
    pending = list(structure.constraints)
    while pending:
        deferred: list[ExpandedConstraint] = []
        for constraint in pending:
            unknown = constraint.attributes - reached
            if not unknown:
                continue
            if len(unknown) != 1:
                deferred.append(constraint)
                continue
            output = next(iter(unknown))
            if isinstance(constraint.operation, BasicTransform):
                declared = ".".join((*constraint.path, constraint.operation.__bilt_name__))
                inputs = {
                    ".".join((*constraint.path, parameter)) for parameter in constraint.operation.__bilt_parameters__
                }
                if output != declared or not inputs <= reached:
                    deferred.append(constraint)
                    continue
            producers[output] = constraint
            reached.add(output)
        if len(deferred) == len(pending):
            coupled = _coupled_linear_producers(deferred, reached)
            if not coupled:
                break
            producers.update(coupled)
            reached.update(coupled)
        pending = deferred

    return producers


def _coupled_linear_producers(
    constraints: list[ExpandedConstraint], reached: set[str]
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

    assigned = _matched_linear_constraints(constraints, reached)
    dependencies = rx.PyDiGraph(multigraph=False)
    nodes = {name: dependencies.add_node(name) for name in sorted(assigned)}
    for output, constraint in assigned.items():
        for name in sorted(constraint.attributes - reached - {output}):
            if name in nodes:
                dependencies.add_edge(nodes[name], nodes[output], None)

    for component in rx.strongly_connected_components(dependencies):
        if len(component) < 2:  # noqa: PLR2004 - only coupled blocks need a hint
            continue
        closure = set(component)
        for node in component:
            closure.update(rx.ancestors(dependencies, node))
        selected = {
            typing.cast("str", dependencies[node]): assigned[typing.cast("str", dependencies[node])] for node in closure
        }
        if any(row.attributes - reached - selected.keys() for row in selected.values()):
            continue
        if _supported_linear_component(selected):
            return selected
    return {}


def _matched_linear_constraints(
    constraints: list[ExpandedConstraint], reached: set[str]
) -> dict[str, ExpandedConstraint]:
    """Choose one maximum matching in the unresolved equation incidence graph."""
    incidence = rx.PyGraph(multigraph=False)
    names = sorted({name for row in constraints for name in row.attributes - reached})
    attribute_nodes = {name: incidence.add_node(name) for name in names}
    for constraint in constraints:
        row = incidence.add_node(constraint)
        for name in sorted(constraint.attributes - reached):
            incidence.add_edge(row, attribute_nodes[name], None)

    assignments: dict[str, ExpandedConstraint] = {}
    for first, second in rx.max_weight_matching(incidence, max_cardinality=True):
        row, attribute = (second, first) if isinstance(incidence[first], str) else (first, second)
        assignments[typing.cast("str", incidence[attribute])] = typing.cast("ExpandedConstraint", incidence[row])
    return assignments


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
            extract_supported_linear_block(block)
        else:
            block = QualifiedBlock(
                rows=tuple(
                    QualifiedEquation(typing.cast("BasicEquation", selected[name].operation), selected[name].path)
                    for name in outputs
                ),
                unknowns=tuple(outputs),
            )
            extract_supported_qualified_block(block)
    except BiltAnalysisError:
        return False
    return True


def preferred_child_boundaries(
    incidence: FullIncidenceGraph, producers: dict[str, ExpandedConstraint], output: str
) -> dict[str, frozenset[str]]:
    """Project target dependencies onto immediate child ports as route hints."""
    child_ports = {
        child.__bilt_name__: frozenset(child.__bilt_parameters__)
        for node in incidence.constituent_nodes
        if isinstance(child := incidence.graph[node], SubSystemConstituent)
    }

    boundaries: dict[str, frozenset[str]] = {}
    pending = [output]
    visited: set[str] = set()
    while pending:
        port = pending.pop()
        if port in visited or (source := producers.get(port)) is None:
            continue
        visited.add(port)
        pending.extend(sorted(source.attributes - {port}))
        if source.path and (ports := child_ports.get(source.path[0])) is not None and port in ports:
            boundary = _project_boundary(producers, port, ports, source.path[0])
            if boundary is not None:
                boundaries[port] = boundary
    return boundaries


def _project_boundary(
    producers: dict[str, ExpandedConstraint], output: str, ports: frozenset[str], child: str
) -> frozenset[str] | None:
    """Follow internal dependencies to ports that can be supplied to the child."""
    boundary: set[str] = set()
    pending = list(producers[output].attributes - {output})
    visited = {output}
    while pending:
        port = pending.pop()
        if port == output:
            return None
        if port in visited:
            continue
        visited.add(port)
        if port in ports:
            boundary.add(port)
            continue
        source = producers.get(port)
        if source is None or source.path[:1] != (child,):
            return None
        pending.extend(source.attributes - {port})
    return frozenset(boundary)
