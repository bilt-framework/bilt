"""Combine bounded exact witness search with independent model validation."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from bilt.core._conservation_witness import search_conservation_witness
from bilt.core._derivative_counterexample import validate_derivative_counterexample
from bilt.core._mathematical_properties import Conservation, Convexity, DifferentialIdentity, Monotonicity
from bilt.core._point_counterexample import validate_point_counterexample
from bilt.core._property_witness import search_property_witnesses

if TYPE_CHECKING:
    from collections.abc import Mapping

    from bilt.core._derivative_counterexample import DerivativeCounterexample
    from bilt.core._point_counterexample import PointCounterexample
    from bilt.core._property_verification import PropertyVerification
    from bilt.core._system._implementation import Implementation
    from bilt.symbolic._algebra._witness import ExactCoordinate, PolynomialWitness

type ValidatedCounterexample = PointCounterexample | DerivativeCounterexample


@dataclass(frozen=True, slots=True)
class CounterexampleSearch:
    """Conditional disproof or unresolved search with bounded-work accounting."""

    status: Literal["disproven", "unknown"]
    witness: PolynomialWitness | None = None
    validation: ValidatedCounterexample | None = None
    examined: int = 0
    rejected: int = 0
    exhausted: bool = False
    reason: str | None = None


def search_counterexample(
    implementation: Implementation,
    verification: PropertyVerification,
    *,
    candidates: Mapping[str, tuple[ExactCoordinate, ...]] | None = None,
    max_points: int = 256,
) -> CounterexampleSearch:
    """Search unresolved obligations and independently validate violations.

    Budget is per residual. Rejected candidates do not terminate a search.
    Each residual search stops at its first validated violation. The report
    retains the first validated violation across obligations. Exhaustion does not prove a law.
    The supplied verification must belong to this implementation. Physical
    applicability and external domain restrictions remain caller obligations.
    """
    if max_points < 1:
        msg = "Witness search budget must be positive."
        raise ValueError(msg)
    if verification.status == "proven":
        return CounterexampleSearch("unknown", reason="Property already proven.")

    accepted: list[tuple[PolynomialWitness, ValidatedCounterexample]] = []
    rejected = 0

    def accept(witness: PolynomialWitness) -> bool:
        nonlocal rejected
        coordinates = dict(witness.coordinates)
        validation: ValidatedCounterexample
        if isinstance(verification.property, (DifferentialIdentity, Monotonicity, Convexity)):
            validation = validate_derivative_counterexample(implementation, verification, coordinates)
        else:
            validation = validate_point_counterexample(implementation, verification, coordinates)
        if validation.status == "violated":
            if not accepted:
                accepted.append((witness, validation))
            return True
        rejected += 1
        return False

    if isinstance(verification.property, Conservation):
        result = search_conservation_witness(
            implementation, verification, candidates=candidates, max_points=max_points, accept=accept
        )
        searches = () if result.search is None else (result.search,)
        reason = result.reason
    else:
        properties = search_property_witnesses(
            verification, candidates=candidates, max_points=max_points, accept=accept
        )
        searches = tuple(search for _, search in properties.searches)
        reason = properties.reason
    examined = sum(search.examined for search in searches)
    if accepted:
        witness, validation = accepted[0]
        return CounterexampleSearch("disproven", witness, validation, examined, rejected)
    exhausted = bool(searches) and all(search.exhausted for search in searches)
    return CounterexampleSearch(
        "unknown",
        examined=examined,
        rejected=rejected,
        exhausted=exhausted,
        reason=reason or "No validated counterexample within the search grid and budget.",
    )
