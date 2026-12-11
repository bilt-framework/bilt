"""Preview verification of scoped physical theory expectations."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from bilt._preview import require_preview
from bilt.core._property_verification import verify_bound_property
from bilt.core._theory_binding import bind_theory

if TYPE_CHECKING:
    from collections.abc import Mapping

    from bilt.core._physical_theory import PhysicalTheory
    from bilt.core._property_matching import PropertyMatch
    from bilt.core._property_verification import PropertyVerification
    from bilt.core._system._implementation import Implementation
    from bilt.core._theory_binding import TheoryBinding

type TheoryPropertyStatus = Literal["proven", "different", "unknown", "unmatched", "not_applicable"]


@dataclass(frozen=True, slots=True)
class TheoryPropertyResult:
    """One theory expectation, its semantic binding and optional mathematical evidence."""

    match: PropertyMatch
    status: TheoryPropertyStatus
    verification: PropertyVerification | None = None
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class TheoryReport:
    """Conditional verification report, including skipped and unmatched expectations."""

    binding: TheoryBinding
    results: tuple[TheoryPropertyResult, ...]

    @property
    def all_proven(self) -> bool:
        """Require an applicable theory and a proof for every declared property."""
        return (
            self.binding.status == "applicable"
            and bool(self.results)
            and all(result.status == "proven" for result in self.results)
        )


def _verify_match(implementation: Implementation, binding: TheoryBinding, match: PropertyMatch) -> TheoryPropertyResult:
    if binding.status == "not_applicable":
        return TheoryPropertyResult(match, "not_applicable", reason="A contextual requirement was rejected.")
    signs = binding.sign_assumptions
    if signs is None:
        return TheoryPropertyResult(match, "unknown", reason="Applicability or coordinate assumptions are unresolved.")
    if match.bound is None:
        return TheoryPropertyResult(match, "unmatched", reason=f"Semantic property match is {match.status}.")
    try:
        evidence = verify_bound_property(
            implementation, match.bound, independent=binding.independent, assumptions=dict(signs)
        )
    except ValueError as error:
        # A theory may contain a law with roles incompatible with this boundary.
        return TheoryPropertyResult(match, "unknown", reason=str(error))
    return TheoryPropertyResult(match, evidence.status, evidence, evidence.reason)


def verify(  # noqa: PLR0913
    implementation: Implementation,
    *,
    theory: PhysicalTheory,
    scope: frozenset[str],
    independent: frozenset[str],
    assertions: Mapping[str, bool],
    preview: bool = False,
) -> TheoryReport:
    """Match and verify the expectations of a caller-selected physical theory.

    Scope, independent coordinates and contextual assertions are supplied by
    the caller. Sign assumptions in the theory are conditional, not derived
    facts. The model is neither modified nor solved. An unmatched role or
    unsupported property is not proof of a violation, and a formal difference
    is not a validated physical counterexample.
    """
    require_preview("mathematical_verification", enabled=preview)
    binding = bind_theory(
        theory,
        implementation.system.__bilt_port_declarations__,
        scope=frozenset(scope),
        independent=frozenset(independent),
        assertions=assertions,
    )
    return TheoryReport(binding, tuple(_verify_match(implementation, binding, match) for match in binding.properties))
