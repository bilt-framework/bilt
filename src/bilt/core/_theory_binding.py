"""Bind physical theories without inferring applicability or independence."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from bilt.core._physical_theory import assess_applicability
from bilt.core._property_matching import match_property, quantity_candidates

if TYPE_CHECKING:
    from collections.abc import Mapping

    from bilt.core._physical_theory import ApplicabilityAssessment, CoordinateSign, PhysicalTheory
    from bilt.core._port_declaration import PortDeclaration
    from bilt.core._property_matching import PropertyMatch
    from bilt.symbolic._algebra._sign import SignAssumption


@dataclass(frozen=True, slots=True)
class AssumptionBinding:
    """A candidate assumption binding, not evidence that the sign holds."""

    assumption: CoordinateSign
    candidates: tuple[str, ...]
    independent: frozenset[str]

    @property
    def field(self) -> str | None:
        """Return the uniquely matched independent field, if any."""
        if len(self.candidates) == 1 and self.candidates[0] in self.independent:
            return self.candidates[0]
        return None


@dataclass(frozen=True, slots=True)
class TheoryBinding:
    """Scoped matching results, separate from mathematical verification."""

    theory: PhysicalTheory
    scope: frozenset[str]
    independent: frozenset[str]
    applicability: ApplicabilityAssessment
    properties: tuple[PropertyMatch, ...]
    assumptions: tuple[AssumptionBinding, ...]

    @property
    def status(self) -> Literal["applicable", "not_applicable", "unknown"]:
        """Require confirmed context and all assumptions to be bound."""
        if self.applicability.status != "applicable":
            return self.applicability.status
        return "unknown" if any(item.field is None for item in self.assumptions) else "applicable"

    @property
    def sign_assumptions(self) -> tuple[tuple[str, SignAssumption], ...] | None:
        """Never supply a partial set of assumptions or apply an unconfirmed theory."""
        if self.status != "applicable":
            return None
        return tuple((field, item.assumption.sign) for item in self.assumptions if (field := item.field) is not None)


def bind_theory(
    theory: PhysicalTheory,
    declarations: Mapping[str, PortDeclaration],
    *,
    scope: frozenset[str],
    independent: frozenset[str],
    assertions: Mapping[str, bool],
) -> TheoryBinding:
    """Resolve properties and sign assumptions within one caller-defined physical scope.

    Match exact semantic kinds and dimensions. Missing or ambiguous property
    roles remain visible individually. Sign assumptions are conditional,
    require unique independent fields, and never become model equations.
    """
    if not scope <= declarations.keys() or not independent <= scope:
        msg = "Independent fields must be within a declared physical scope."
        raise ValueError(msg)
    assessment = assess_applicability(theory, assertions)
    return TheoryBinding(
        theory,
        scope,
        independent,
        assessment,
        tuple(match_property(property_, declarations, scope=scope) for property_ in theory.properties),
        tuple(
            AssumptionBinding(assumption, quantity_candidates(assumption.quantity, declarations, scope), independent)
            for assumption in theory.assumptions
        ),
    )
