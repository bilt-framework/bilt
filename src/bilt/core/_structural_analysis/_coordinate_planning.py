"""Bounded coordinate-level structural analysis using compact incidence.

This is an analysis primitive, not a numerical solver or a replacement for
the existing production whole-port planner. Structural matching cannot
establish numerical rank or consistency.
"""

import dataclasses
import typing

from bilt._native import coordinate_blocks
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
    unknown_coordinates = [typing.cast("UnknownCoordinate", graph[i]) for i in range(len(unknowns))]
    residuals = [typing.cast("ResidualCoordinate", graph[i]) for i in range(len(unknowns), graph.num_nodes())]
    rows: list[list[int]] = [[] for _ in residuals]
    for row, column in graph.edge_list():
        rows[row - len(unknowns)].append(column)
    known_only = tuple(residual for residual, row in zip(residuals, rows, strict=True) if not row)
    by_coordinate = {coordinate: i for i, coordinate in enumerate(unknown_coordinates)}
    pending = targets - known_coordinates
    if not pending <= by_coordinate.keys():
        message = "Requested coordinate is not in the declared unknown domains."
        raise BiltCompactIncidenceError(message)
    if not pending:
        return CoordinatePlan((), known_only)
    numeric = {c: i for i, c in enumerate(sorted(unknown_coordinates, key=_coordinate_key))}
    display = {c: i for i, c in enumerate(sorted(unknown_coordinates, key=repr))}
    keys = [(numeric[c], display[c]) for c in unknown_coordinates]
    blocks = coordinate_blocks(rows, keys, [by_coordinate[target] for target in pending])
    if blocks is None:
        message = "Requested coordinates are not in a structurally well-determined region."
        raise BiltCompactIncidenceError(message)
    return CoordinatePlan(
        tuple(tuple(CoordinateStep(unknown_coordinates[i], residuals[j]) for i, j in block) for block in blocks),
        known_only,
    )
