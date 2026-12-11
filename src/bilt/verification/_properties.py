"""Preview verification of explicitly bound mathematical properties."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from bilt._preview import require_preview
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


def verify_properties(
    implementation: Implementation,
    properties: Iterable[MathematicalProperty[str]],
    *,
    independent: frozenset[str],
    assumptions: Mapping[str, SignAssumption] | None = None,
    preview: bool = False,
) -> PropertyReport:
    """Verify bound property expectations without inserting equations.

    The caller establishes physical applicability and admissibility of the
    independent coordinates and sign assumptions. A proof is conditional;
    different denotes a formal mismatch, not a validated counterexample.
    The result does not establish physical correctness or model feasibility.
    """
    require_preview("mathematical_verification", enabled=preview)
    selected = frozenset(independent)
    signs = dict(assumptions or {})
    if not selected <= implementation.system.__bilt_port_declarations__.keys() or not signs.keys() <= selected:
        msg = "Sign assumptions must concern declared independent coordinates only."
        raise ValueError(msg)
    if any(value not in ("nonnegative", "nonpositive") for value in signs.values()):
        msg = "Unsupported sign assumption."
        raise ValueError(msg)
    return PropertyReport(
        selected,
        tuple(sorted(signs.items())),
        tuple(
            verify_bound_property(implementation, property_, independent=selected, assumptions=signs)
            for property_ in properties
        ),
    )
