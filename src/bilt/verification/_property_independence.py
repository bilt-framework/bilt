"""Attribute exact equality identification to individual physical properties."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from bilt._preview import require_preview
from bilt.symbolic._algebra._invariants import _nullspace

if TYPE_CHECKING:
    from bilt.core._property_matching import MathematicalProperty
    from bilt.symbolic._algebra._linear_inequalities import Rows

    from ._identification import ConstitutiveIdentification


@dataclass(frozen=True, slots=True)
class PropertyContribution:
    """Information supplied by one equality property in the candidate family."""

    property: MathematicalProperty[str]
    rank_gain: int
    essential: bool


@dataclass(frozen=True, slots=True)
class PropertyIndependence:
    """Equality-only rank analysis, retaining the original property order.

    The minimal subset is inclusion-minimal, not guaranteed minimum-cardinality.
    It preserves the complete affine equality solution, even if that solution
    still has free parameters.
    """

    status: Literal["identified", "underdetermined", "inconsistent", "unknown"]
    contributions: tuple[PropertyContribution, ...] = ()
    minimal_subset: tuple[int, ...] = ()
    degrees_of_freedom: int | None = None
    reason: str | None = None


def _rank(groups: tuple[Rows, ...], indices: tuple[int, ...], columns: int) -> int:
    matrix = [list(row[:-1]) for index in indices for row in groups[index]]
    return columns - len(_nullspace(matrix, columns))


def assess_property_independence(report: ConstitutiveIdentification, *, preview: bool = False) -> PropertyIndependence:
    """Compare equality rank gains, essential laws and one minimal subset.

    Rank gain depends on property order; essential means that removing this
    property alone enlarges the complete affine equality solution. Only
    consistent, checked equalities are analysed. Sign certificates and
    unchecked properties are excluded, and neither rank nor a minimal
    subset establishes physical admissibility or completeness of a theory.
    """
    require_preview("mathematical_verification", enabled=preview)
    solution = report.equality_solution
    if solution is None:
        return PropertyIndependence("unknown", reason=report.reason or "No equality solution.")
    if solution.status == "inconsistent":
        return PropertyIndependence("inconsistent", reason="Equality family is inconsistent.")
    groups = report.equality_constraints
    properties = report.checked_properties
    if len(groups) != len(properties) or tuple(row for group in groups for row in group) != solution.constraints:
        return PropertyIndependence("unknown", reason="Missing or inconsistent equality constraint provenance.")
    columns = len(solution.parameters)
    indices = tuple(range(len(groups)))
    full_rank = _rank(groups, indices, columns)
    previous = 0
    contributions = []
    for index, property_ in enumerate(properties):
        current = _rank(groups, indices[: index + 1], columns)
        without = tuple(item for item in indices if item != index)
        essential = _rank(groups, without, columns) < full_rank
        contributions.append(PropertyContribution(property_, current - previous, essential))
        previous = current
    # Remove later redundant properties first, preserving a deterministic
    # preference for the earliest laws. Consistency guarantees rank equality
    # is sufficient for equality of the nested affine solution sets.
    minimal = indices
    for index in reversed(indices):
        candidate = tuple(item for item in minimal if item != index)
        if _rank(groups, candidate, columns) == full_rank:
            minimal = candidate
    return PropertyIndependence(solution.status, tuple(contributions), minimal, columns - full_rank)
