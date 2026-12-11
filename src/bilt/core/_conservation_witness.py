"""Expand signed conservation expectations over independent scalar coordinates."""

from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

from bilt._base_error import BiltError
from bilt.core._property_expansion import expand_property_quantities
from bilt.core._signed_conservation import SignedConservationEvidence
from bilt.symbolic._algebra._polynomial import Polynomial, PolynomialAnalysisError, as_polynomial
from bilt.symbolic._algebra._witness import find_polynomial_witness

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from bilt.core._property_verification import PropertyVerification
    from bilt.core._system._implementation import Implementation
    from bilt.symbolic._algebra._polynomial import Monomial
    from bilt.symbolic._algebra._witness import ExactCoordinate, PolynomialWitness, WitnessSearch


@dataclass(frozen=True, slots=True)
class ConservationWitnessSearch:
    """Expanded residual and candidate search, not a feasibility certificate."""

    residual: Polynomial | None = None
    source_equations: frozenset[str] = frozenset()
    search: WitnessSearch | None = None
    reason: str | None = None


def search_conservation_witness(
    implementation: Implementation,
    verification: PropertyVerification,
    *,
    candidates: Mapping[str, tuple[ExactCoordinate, ...]] | None = None,
    max_points: int = 256,
    accept: Callable[[PolynomialWitness], bool] | None = None,
) -> ConservationWitnessSearch:
    """Expand a signed sum into the declared independent boundary and search.

    Reuse constant-coefficient polynomial isolation. A candidate violation
    must subsequently satisfy every equation at its reconstructed point.
    An identically zero expanded residual does not replace a proof certificate.
    """
    if max_points < 1:
        msg = "Witness search budget must be positive."
        raise ValueError(msg)
    evidence = verification.evidence
    if not isinstance(evidence, SignedConservationEvidence):
        return ConservationWitnessSearch(reason="No signed conservation evidence.")
    if verification.status == "proven":
        return ConservationWitnessSearch(reason="Conservation already proven.")
    try:
        residual, sources = _expand(implementation, evidence, verification.independent)
    except (BiltError, PolynomialAnalysisError, NotImplementedError) as error:
        return ConservationWitnessSearch(reason=str(error))
    return ConservationWitnessSearch(
        residual,
        sources,
        find_polynomial_witness(
            residual,
            "zero",
            independent=verification.independent,
            assumptions=dict(verification.assumptions),
            candidates=candidates,
            max_points=max_points,
            accept=accept,
        ),
    )


def _expand(
    implementation: Implementation, evidence: SignedConservationEvidence, independent: frozenset[str]
) -> tuple[Polynomial, frozenset[str]]:
    coefficients = evidence.residual.coefficients
    fields = tuple(sorted(term[0] for term in coefficients))
    expanded = expand_property_quantities(implementation, fields, independent)
    terms: dict[Monomial, Fraction] = {}
    sources: set[str] = set()
    for item in expanded:
        sources.update(item.source_equations)
        factor = coefficients[(item.quantity,)]
        for term, coefficient in as_polynomial(item.expression).coefficients.items():
            terms[term] = terms.get(term, Fraction()) + factor * coefficient
    residual = Polynomial(terms)
    if len(residual.coefficients) > 256:  # noqa: PLR2004
        msg = "Expanded conservation residual exceeds polynomial term budget."
        raise PolynomialAnalysisError(msg)
    if any(not set(term) <= independent for term in residual.coefficients):
        msg = "Expanded conservation residual has unresolved coordinates."
        raise PolynomialAnalysisError(msg)
    return residual, frozenset(sources)
