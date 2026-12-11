"""Preview verification of explicitly bound mathematical properties."""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from bilt._preview import require_preview
from bilt.core._counterexample_search import search_counterexample
from bilt.core._property_verification import PropertyVerification, verify_bound_property

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from bilt.core._property_matching import MathematicalProperty
    from bilt.core._system._implementation import Implementation
    from bilt.symbolic._algebra._sign import SignAssumption


@dataclass(frozen=True, slots=True)
class PropertyReport:
    """Independent mathematical evidence for each requested property."""

    independent: frozenset[str]
    assumptions: tuple[tuple[str, SignAssumption], ...]
    results: tuple[PropertyVerification, ...]

    @property
    def all_proven(self) -> bool:
        """Require a nonempty report in which every requested property is proven."""
        return bool(self.results) and all(result.status == "proven" for result in self.results)


def _with_counterexample(
    implementation: Implementation, result: PropertyVerification, *, max_points: int
) -> PropertyVerification:
    if result.status in ("proven", "disproven"):
        return result
    search = search_counterexample(implementation, result, max_points=max_points)
    return replace(
        result,
        status="disproven" if search.status == "disproven" else result.status,
        counterexample=search,
        symbolic_status=result.status,
    )


def verify_properties(  # noqa: PLR0913
    implementation: Implementation,
    properties: Iterable[MathematicalProperty[str]],
    *,
    independent: frozenset[str],
    assumptions: Mapping[str, SignAssumption] | None = None,
    preview: bool = False,
    counterexamples: bool = False,
    max_counterexample_points: int = 256,
) -> PropertyReport:
    """Verify bound property expectations without inserting equations.

    The caller establishes physical applicability and admissibility of the
    independent coordinates and sign assumptions. A proof is conditional;
    different denotes a formal mismatch, not a validated counterexample.
    Opt-in counterexample search validates exact witnesses against model
    equations and explicit sign assumptions. Its budget is per residual.
    No witness does not establish a proof. Physical domain restrictions
    beyond those assumptions remain caller obligations.
    """
    require_preview("mathematical_verification", enabled=preview)
    if max_counterexample_points < 1:
        msg = "Counterexample search budget must be positive."
        raise ValueError(msg)
    selected = frozenset(independent)
    signs = dict(assumptions or {})
    if not selected <= implementation.system.__bilt_port_declarations__.keys() or not signs.keys() <= selected:
        msg = "Sign assumptions must concern declared independent coordinates only."
        raise ValueError(msg)
    if any(value not in ("nonnegative", "nonpositive") for value in signs.values()):
        msg = "Unsupported sign assumption."
        raise ValueError(msg)
    results = tuple(
        verify_bound_property(implementation, property_, independent=selected, assumptions=signs)
        for property_ in properties
    )
    if counterexamples:
        results = tuple(
            _with_counterexample(implementation, result, max_points=max_counterexample_points) for result in results
        )
    return PropertyReport(selected, tuple(sorted(signs.items())), results)
