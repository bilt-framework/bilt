import dataclasses
import typing

from bilt.core._structural_analysis._causalization_block_solver._errors import (
    BiltOverconstrainedError,
    BiltUnderconstrainedError,
)
from bilt.core._structural_analysis._causalization_block_solver._expand_structure import (
    ExpansionSnapshot,
    StructuralExpansion,
)

from ._dm import DMPartition, dulmage_mendelsohn, partition_ids

if typing.TYPE_CHECKING:
    import collections.abc

    import rustworkx as rx

    from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import (
        FullIncidenceGraph,
    )


@dataclasses.dataclass(frozen=True)
class ValidatedStructure:
    """The full validated scope and its well-determined execution-preflight region."""

    snapshot: ExpansionSnapshot
    well_determined: ExpansionSnapshot


def validate_structure(
    graph: rx.PyGraph,
    attribute_nodes: frozenset[int],
    input_nodes: frozenset[int],
    *,
    required_nodes: frozenset[int] | None = None,
) -> DMPartition:
    """Validate a scoped constraint graph after fixing supplied inputs.

    The caller establishes the constraint scope. By default every unknown
    attribute is required. With required_nodes, deficiencies unrelated to
    those requested attributes are retained in the result without raising.
    """
    unknown_nodes = attribute_nodes - input_nodes
    partition = dulmage_mendelsohn(graph, attribute_nodes, supplied=attribute_nodes & input_nodes)
    required = unknown_nodes if required_nodes is None else required_nodes - input_nodes
    _validate_partition(partition, unknown_nodes, required, lambda node: str(graph[node]))
    return partition


def _validate_partition(
    partition: DMPartition,
    unknown_nodes: frozenset[int],
    required: frozenset[int],
    label: collections.abc.Callable[[int], str],
) -> None:
    if partition.overdetermined:
        constituents = sorted(label(node) for node in partition.overdetermined - unknown_nodes)
        message = (
            f"Overconstrained problem involving constituents: "
            f"{', '.join(constituents)}. Reassess the supplied constituents."
        )
        raise BiltOverconstrainedError(message)

    if partition.underdetermined & required:
        attributes = sorted(label(node) for node in partition.underdetermined & unknown_nodes)
        message = f"Underconstrained problem involving attributes: {', '.join(attributes)}."
        raise BiltUnderconstrainedError(message)


def validate_snapshot(
    snapshot: ExpansionSnapshot, *, required: str | None = None
) -> tuple[DMPartition, dict[str, int]]:
    """Validate complete indexed expanded incidence, without materialising a graph."""
    attributes, edges = snapshot.incidence_table()
    attribute_nodes = frozenset(attributes.values())
    names = tuple(attributes)
    row_start = len(names)

    def label(node: int) -> str:
        return names[node] if node < row_start else snapshot.constraints[node - row_start].label

    partition = partition_ids(list(range(row_start + len(snapshot.constraints))), list(attribute_nodes), edges, [])
    required_nodes = attribute_nodes if required is None else frozenset({attributes[required]})
    _validate_partition(partition, attribute_nodes, required_nodes, label)
    return partition, attributes


def validate_request_structure(
    incidence: FullIncidenceGraph,
    available: collections.abc.Set[str],
    output: str,
) -> ValidatedStructure | None:
    """Expand relevant children structurally, then validate the combined scope.

    Unresolved child boundaries are not independent equation rows. Expand every
    boundary reached in the unknown request scope before definitive DM analysis.
    Parent and child primitives remain simultaneous constraints; execution choices
    and previous compilation failures do not affect this graph. Return the
    full snapshot and its well-determined region, or None for a supplied target.
    """
    if output in available:
        return None

    snapshot = StructuralExpansion(incidence, available, output).finish()
    try:
        partition, attributes = validate_snapshot(snapshot, required=output)
    except (BiltUnderconstrainedError, BiltOverconstrainedError) as error:
        message = f"Cannot compute {output} from available inputs {sorted(available)}. {error}"
        raise type(error)(message) from error

    row_start = len(attributes)
    well_attributes = frozenset(name for name, node in attributes.items() if node in partition.well_determined)
    # Rows have the same IDs as the legacy graph, in original source order.
    well_constraints = tuple(
        constraint
        for node, constraint in enumerate(snapshot.constraints, start=row_start)
        if node in partition.well_determined
    )
    return ValidatedStructure(
        snapshot=snapshot,
        well_determined=dataclasses.replace(
            snapshot,
            attributes=well_attributes | snapshot.available,
            constraints=well_constraints,
        ),
    )
