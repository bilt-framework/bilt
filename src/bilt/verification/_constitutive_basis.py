"""Generate bounded dimensionally homogeneous scalar monomial bases."""

from dataclasses import dataclass
from itertools import combinations_with_replacement
from math import comb
from typing import TYPE_CHECKING, Literal

from bilt._preview import require_preview
from bilt.units.dimensions import DIMENSIONLESS

if TYPE_CHECKING:
    from collections.abc import Mapping

    from bilt.symbolic._algebra._polynomial import Monomial
    from bilt.units import Dimension


@dataclass(frozen=True, slots=True)
class ConstitutiveBasis:
    """Complete bounded monomial basis, or an explicitly unsupported search."""

    target: Dimension
    variables: tuple[str, ...]
    max_degree: int
    status: Literal["complete", "unknown"]
    monomials: tuple[Monomial, ...] = ()
    reason: str | None = None


def generate_constitutive_basis(
    dimensions: Mapping[str, Dimension],
    target: Dimension,
    *,
    max_degree: int = 3,
    max_candidates: int = 4096,
    preview: bool = False,
) -> ConstitutiveBasis:
    """Enumerate dimensionally compatible monomials with dimensionless coefficients.

    Include the constant monomial for a dimensionless target. Repeated names
    denote powers. Search by increasing degree and lexicographic order,
    using exact Bilt dimensional products including tags. Only nonnegative
    integer powers of caller-supplied relative scalar coordinates are used.
    The degree cap leaves one polynomial degree for an unknown coefficient
    under the current exact polynomial normalisation budget of four.
    A budget failure returns no partial basis, never a claim of completeness.
    No physical relevance, independence or constitutive law is inferred.
    """
    require_preview("mathematical_verification", enabled=preview)
    if not 0 <= max_degree <= 3:  # noqa: PLR2004
        msg = "Constitutive basis degree must be between zero and three."
        raise ValueError(msg)
    if max_candidates < 1:
        msg = "Candidate budget must be positive."
        raise ValueError(msg)
    variables = tuple(sorted(dimensions))
    if any(not name for name in variables):
        msg = "Coordinate names must be nonempty."
        raise ValueError(msg)
    if comb(len(variables) + max_degree, max_degree) > max_candidates:
        return ConstitutiveBasis(target, variables, max_degree, "unknown", reason="Monomial candidate budget exceeded.")
    terms: list[Monomial] = []
    for degree in range(max_degree + 1):
        for term in combinations_with_replacement(variables, degree):
            dimension = DIMENSIONLESS
            for name in term:
                dimension *= dimensions[name]
            if dimension == target:
                terms.append(term)
    return ConstitutiveBasis(target, variables, max_degree, "complete", tuple(terms))
