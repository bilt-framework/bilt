"""Bind reusable physical theories before constitutive identification."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from bilt._preview import require_preview
from bilt.core._theory_binding import bind_theory

from ._identification import identify_constitutive

if TYPE_CHECKING:
    from collections.abc import Mapping

    from bilt.core._physical_theory import PhysicalTheory
    from bilt.core._system._implementation import Implementation
    from bilt.core._theory_binding import TheoryBinding

    from ._identification import ConstitutiveIdentification


@dataclass(frozen=True, slots=True)
class TheoryIdentification:
    """Conditional semantic binding and optional complete-bound identification."""

    binding: TheoryBinding
    identification: ConstitutiveIdentification | None = None
    reason: str | None = None


def identify_theory(  # noqa: PLR0913
    implementation: Implementation,
    *,
    theory: PhysicalTheory,
    scope: frozenset[str],
    parameters: frozenset[str],
    independent: frozenset[str],
    assertions: Mapping[str, bool],
    preview: bool = False,
) -> TheoryIdentification:
    """Identify coefficients using a caller-selected, explicitly applicable theory.

    All roles and coordinate signs must bind before analysis. Coefficients
    are declared interface fields and must be distinct from the state
    boundary. No role, sign or contextual assertion is inferred from the
    equations. The complete implementation is expanded and replayed even
    when the semantic matching scope is smaller than its interface.
    """
    require_preview("mathematical_verification", enabled=preview)
    if (
        not parameters
        or parameters & independent
        or not parameters <= implementation.system.__bilt_port_declarations__.keys()
    ):
        msg = "Parameters must be distinct declared fields outside the state boundary."
        raise ValueError(msg)
    binding = bind_theory(
        theory,
        implementation.system.__bilt_port_declarations__,
        scope=frozenset(scope),
        independent=frozenset(independent),
        assertions=assertions,
    )
    signs = binding.sign_assumptions
    if signs is None:
        return TheoryIdentification(binding, reason="Applicability or state assumptions are unresolved or rejected.")
    properties = tuple(match.bound for match in binding.properties if match.bound is not None)
    if len(properties) != len(binding.properties):
        return TheoryIdentification(binding, reason="One or more theory property roles are missing or ambiguous.")
    try:
        identification = identify_constitutive(
            implementation,
            properties,
            parameters=parameters,
            independent=independent,
            assumptions=dict(signs),
            preview=True,
        )
    except ValueError as error:
        return TheoryIdentification(binding, reason=str(error))
    return TheoryIdentification(binding, identification)
