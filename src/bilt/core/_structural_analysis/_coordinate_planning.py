"""Bounded coordinate-level structural analysis using compact incidence.

This is an analysis primitive, not a numerical solver or a replacement for
the existing production whole-port planner. Structural matching cannot
establish numerical rank or consistency.
"""

import dataclasses
import typing

import rustworkx as rx

from bilt.core._structural_analysis._causalization_block_solver._dm import dulmage_mendelsohn
from bilt.core._structural_analysis._compact_incidence import (
    BiltCompactIncidenceError,
    CompactIncidence,
    ResidualCoordinate,
    UnknownCoordinate,
)

if typing.TYPE_CHECKING:
    from bilt.core._domain_registry import DomainRegistry


@dataclasses.dataclass(frozen=True, slots=True)
class CoordinateStep:
    """A residual assigned to an unknown scalar coordinate."""

    output: UnknownCoordinate
    residual: ResidualCoordinate


@dataclasses.dataclass(frozen=True, slots=True)
class CoordinatePlan:
    """Dependency-ordered blocks and residuals requiring consistency checks."""

    blocks: tuple[tuple[CoordinateStep, ...], ...]
    known_only_residuals: tuple[ResidualCoordinate, ...]


def _coordinate_key(coordinate: UnknownCoordinate) -> tuple[str, tuple[int, ...]]:
    return coordinate.name, coordinate.indices


def _matched_steps(graph: rx.PyGraph, unknowns: frozenset[int]) -> dict[int, CoordinateStep]:
    steps = {}
    for first, second in rx.max_weight_matching(graph, max_cardinality=True):
        unknown, residual = (first, second) if first in unknowns else (second, first)
        steps[unknown] = CoordinateStep(
            typing.cast("UnknownCoordinate", graph[unknown]),
            typing.cast("ResidualCoordinate", graph[residual]),
        )
    return steps


def plan_coordinates(  # noqa: PLR0913
    incidence: CompactIncidence,
    bindings: DomainRegistry,
    targets: frozenset[UnknownCoordinate],
    *,
    known_coordinates: frozenset[UnknownCoordinate] = frozenset(),
    max_nodes: int = 4096,
    max_edges: int = 100_000,
) -> CoordinatePlan:
    """Find a structural route to requested coordinates in a bounded graph.

    Known coordinates are removed from unknown incidence, but known-only
    equations are retained as separate consistency checks. Reject targets in
    under- or overdetermined regions rather than silently discarding equations.
    """
    graph, unknowns = incidence.materialize(
        bindings, known_coordinates=known_coordinates, max_nodes=max_nodes, max_edges=max_edges
    )
    known_only = tuple(
        typing.cast("ResidualCoordinate", graph[node])
        for node in graph.node_indices()
        if node not in unknowns and graph.degree(node) == 0
    )
    by_coordinate = {typing.cast("UnknownCoordinate", graph[node]): node for node in unknowns}
    pending = targets - known_coordinates
    if not pending <= by_coordinate.keys():
        message = "Requested coordinate is not in the declared unknown domains."
        raise BiltCompactIncidenceError(message)
    if not pending:
        return CoordinatePlan((), known_only)
    partition = dulmage_mendelsohn(graph, unknowns)
    requested = {by_coordinate[target] for target in pending}
    if not requested <= partition.well_determined:
        message = "Requested coordinates are not in a structurally well-determined region."
        raise BiltCompactIncidenceError(message)
    steps = _matched_steps(graph, unknowns)
    return CoordinatePlan(_ordered_route(graph, steps, requested), known_only)


def _ordered_route(
    graph: rx.PyGraph, steps: dict[int, CoordinateStep], requested: set[int]
) -> tuple[tuple[CoordinateStep, ...], ...]:
    dependency = rx.PyDiGraph(multigraph=False)
    nodes = {unknown: dependency.add_node(step) for unknown, step in steps.items()}
    rows = {
        typing.cast("ResidualCoordinate", graph[index]): index
        for index in graph.node_indices()
        if isinstance(graph[index], ResidualCoordinate)
    }
    for unknown, step in steps.items():
        for consumed in graph.neighbors(rows[step.residual]):
            if consumed != unknown and consumed in nodes:
                dependency.add_edge(nodes[consumed], nodes[unknown], None)
    required = {nodes[node] for node in requested}
    for node in tuple(required):
        required.update(rx.ancestors(dependency, node))
    components = [
        tuple(
            sorted(
                (typing.cast("CoordinateStep", dependency[node]) for node in component),
                key=lambda step: _coordinate_key(step.output),
            )
        )
        for component in rx.strongly_connected_components(dependency)
        if required.intersection(component)
    ]
    condensed = rx.PyDiGraph(multigraph=False)
    block_nodes: dict[UnknownCoordinate, int] = {}
    for component in components:
        index = condensed.add_node(component)
        block_nodes.update({step.output: index for step in component})
    for first, second in dependency.edge_list():
        if first in required and second in required:
            source = block_nodes[typing.cast("CoordinateStep", dependency[first]).output]
            target = block_nodes[typing.cast("CoordinateStep", dependency[second]).output]
            if source != target:
                condensed.add_edge(source, target, None)
    return tuple(rx.lexicographical_topological_sort(condensed, lambda block: repr(block[0].output)))
