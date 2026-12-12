"""Identify generated scalar constitutive families using existing physical constraints."""

from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

from bilt._preview import require_preview
from bilt.symbolic._algebra._polynomial import Polynomial
from bilt.units.dimensions import DIMENSIONLESS

from ._constitutive_basis import generate_constitutive_basis
from ._identification import ConstitutiveIdentification, _identify_family

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from bilt.core._property_matching import MathematicalProperty
    from bilt.symbolic._algebra._polynomial import Monomial
    from bilt.symbolic._algebra._sign import SignAssumption
    from bilt.units import Dimension

    from ._constitutive_basis import ConstitutiveBasis


@dataclass(frozen=True, slots=True)
class ConstitutiveTerm:
    """One generated basis term and its dimensionless coefficient name."""

    quantity: str
    monomial: Monomial
    coefficient: str


@dataclass(frozen=True, slots=True)
class ConstitutiveSynthesis:
    """Generated basis and conditional identification within that basis."""

    bases: tuple[tuple[str, ConstitutiveBasis], ...]
    terms: tuple[ConstitutiveTerm, ...]
    identification: ConstitutiveIdentification


def _terms(bases: tuple[tuple[str, ConstitutiveBasis], ...], occupied: set[str]) -> tuple[ConstitutiveTerm, ...]:
    terms: list[ConstitutiveTerm] = []
    index = 0
    for quantity, basis in bases:
        for monomial in basis.monomials:
            while True:
                name = f"_coefficient_{index:02d}"
                index += 1
                if name not in occupied:
                    break
            terms.append(ConstitutiveTerm(quantity, monomial, name))
    return tuple(terms)


def synthesize_constitutive(
    dimensions: Mapping[str, Dimension],
    targets: Mapping[str, Dimension],
    properties: Iterable[MathematicalProperty[str]],
    *,
    assumptions: Mapping[str, SignAssumption] | None = None,
    preview: bool = False,
) -> ConstitutiveSynthesis:
    """Generate and identify bounded polynomial families over scalar coordinates.

    Each output receives every compatible monomial through degree three with
    an independent dimensionless coefficient. All inputs are relative scalar
    coordinates in coherent units on a domain with nonempty interior. The
    caller establishes physical applicability and boundary admissibility.
    No model equations, dimensional constants or extra laws are inferred.
    Empty or unsupported bases return an unknown identification; a zero-only
    law is not synthesized from an empty basis. Equality identification is
    conditional; sign certificates and unchecked laws retain their meaning.
    """
    require_preview("mathematical_verification", enabled=preview)
    requested = tuple(properties)
    signs = dict(assumptions or {})
    independent = frozenset(dimensions)
    if not targets or independent & targets.keys() or any(not name for name in (*dimensions, *targets)):
        msg = "Targets must be nonempty and disjoint from named state coordinates."
        raise ValueError(msg)
    if not signs.keys() <= independent or any(value not in ("nonnegative", "nonpositive") for value in signs.values()):
        msg = "Sign assumptions must be supported signs of independent state coordinates."
        raise ValueError(msg)
    bases = tuple(
        (name, generate_constitutive_basis(dimensions, target, preview=True))
        for name, target in sorted(targets.items())
    )
    if any(basis.status != "complete" or not basis.monomials for _, basis in bases):
        report = ConstitutiveIdentification(
            None, unchecked_properties=requested, reason="At least one target has an empty or unsupported basis."
        )
        return ConstitutiveSynthesis(bases, (), report)
    terms = _terms(bases, set(dimensions) | set(targets))
    if len(terms) > 32:  # noqa: PLR2004
        report = ConstitutiveIdentification(
            None, unchecked_properties=requested, reason="Coefficient identification supports at most 32 parameters."
        )
        return ConstitutiveSynthesis(bases, terms, report)
    family = {name: Polynomial({(name,): Fraction(1)}) for name in dimensions}
    family.update(
        (name, Polynomial({(*term.monomial, term.coefficient): Fraction(1) for term in terms if term.quantity == name}))
        for name in targets
    )
    parameters = frozenset(term.coefficient for term in terms)
    all_dimensions = {**dimensions, **targets, **dict.fromkeys(parameters, DIMENSIONLESS)}
    report = _identify_family(all_dimensions, family, requested, parameters, independent, signs)
    return ConstitutiveSynthesis(bases, terms, report)
