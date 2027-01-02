import dataclasses
import typing
from functools import cached_property

from bilt._native import NativePlanningSession
from bilt.core._structural_analysis._causalization_block_solver._errors import (
    BiltOverconstrainedError,
    BiltUnderconstrainedError,
)
from bilt.core._structural_analysis._causalization_block_solver._expand_structure import (
    ExpandedConstraint,
    ExpansionSnapshot,
    StructuralExpansion,
)

if typing.TYPE_CHECKING:
    import collections.abc

    from bilt._native import NativeExpandedIncidence
    from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import (
        FullIncidenceGraph,
    )


@dataclasses.dataclass(frozen=True)
class DMPartition:
    """Coarse structural regions, not numerical consistency or solvability."""

    underdetermined: frozenset[int]
    well_determined: frozenset[int]
    overdetermined: frozenset[int]


@dataclasses.dataclass(frozen=True)
class ValidatedStructure:
    """The full validated scope and its well-determined execution-preflight region."""

    expansion: StructuralExpansion
    session: NativePlanningSession

    @cached_property
    def incidence(self) -> NativeExpandedIncidence:
        return self.expansion.incidence()

    @cached_property
    def snapshot(self) -> ExpansionSnapshot:
        well_constraints: tuple[ExpandedConstraint, ...] | None = vars(self).get("well_constraints")
        if well_constraints is None:
            return self.expansion.snapshot()
        resolved = dict(zip(self._well_rows, well_constraints, strict=True))
        return self.expansion.snapshot(resolved=resolved)

    @cached_property
    def _well_rows(self) -> list[int]:
        return self.incidence.well_determined_region()[1]

    @cached_property
    def well_constraints(self) -> tuple[ExpandedConstraint, ...]:
        snapshot: ExpansionSnapshot | None = vars(self).get("snapshot")
        if snapshot is None:
            return self.expansion.constraints(self._well_rows)
        return tuple(snapshot.constraints[row] for row in self._well_rows)


def validate_local_structure(incidence: FullIncidenceGraph, supplied: frozenset[int]) -> DMPartition:
    """Validate an already-selected local scope without materialising its graph."""
    unknown = frozenset(incidence.attribute_nodes.values()) - supplied
    under, well, over = incidence.native.decompose(list(supplied))
    partition = DMPartition(frozenset(under), frozenset(well), frozenset(over))
    _validate_partition(partition, unknown, unknown, lambda node: str(incidence.payload(node)))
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


def validate_request_structure(
    incidence: FullIncidenceGraph,
    available: collections.abc.Set[str],
    output: str,
    *,
    session: NativePlanningSession | None = None,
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

    if session is None:
        session = NativePlanningSession(incidence.native, list(available))
    expansion = StructuralExpansion(incidence, available, output, session=session)
    expansion.complete()
    over, under = session.validation_issues(output)
    if over:
        labels = sorted(row.label for row in expansion.constraints(over))
        message = (
            f"Overconstrained problem involving constituents: {', '.join(labels)}. Reassess the supplied constituents."
        )
        detail = BiltOverconstrainedError(message)
    elif under:
        detail = BiltUnderconstrainedError(f"Underconstrained problem involving attributes: {', '.join(under)}.")
    else:
        return ValidatedStructure(expansion, session)

    message = f"Cannot compute {output} from available inputs {sorted(available)}. {detail}"
    raise type(detail)(message) from detail
