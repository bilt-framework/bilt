"""Translate conditional property evidence into exact candidate witness searches."""

from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Literal

from bilt.core._derivative_sign import DerivativeSignVerification
from bilt.core._differential_verification import DifferentialVerification
from bilt.core._mathematical_properties import BoundaryValue, Even, Odd, Symmetry
from bilt.core._polynomial_bounds import BoundsVerification
from bilt.core._signed_conservation import SignedConservationEvidence
from bilt.symbolic._algebra._equivalence import PolynomialComparison
from bilt.symbolic._algebra._witness import find_polynomial_witness

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from bilt.core._property_verification import PropertyVerification
    from bilt.symbolic._algebra._polynomial import Polynomial
    from bilt.symbolic._algebra._witness import ExactCoordinate, PolynomialWitness, ResidualRequirement, WitnessSearch

type WitnessKind = Literal["point", "derivative", "exchange", "reflection", "conservation"]


@dataclass(frozen=True, slots=True)
class PropertyResidual:
    """Residual obligation and the further validation a witness would need."""

    label: str
    polynomial: Polynomial
    requirement: ResidualRequirement
    kind: WitnessKind


@dataclass(frozen=True, slots=True)
class PropertyWitnessSearch:
    """Candidate searches, never a change to the mathematical proof status."""

    verification: PropertyVerification
    searches: tuple[tuple[PropertyResidual, WitnessSearch], ...] = ()
    reason: str | None = None


def _obligations(verification: PropertyVerification) -> tuple[PropertyResidual, ...]:
    evidence = verification.evidence
    if isinstance(evidence, BoundsVerification):
        return tuple(
            PropertyResidual(label, bound.residual, "nonnegative", "point")
            for label, bound in (("lower", evidence.lower), ("upper", evidence.upper))
            if bound is not None and bound.status != "proven"
        )
    if isinstance(evidence, DifferentialVerification) and evidence.comparison.residual is not None:
        return (PropertyResidual("identity", evidence.comparison.residual, "zero", "derivative"),)
    if isinstance(evidence, DerivativeSignVerification) and evidence.derivative is not None:
        return (PropertyResidual("derivative sign", evidence.derivative, evidence.expected, "derivative"),)
    if isinstance(evidence, PolynomialComparison) and evidence.residual is not None:
        kind: WitnessKind = "point"
        if isinstance(verification.property, Symmetry):
            kind = "exchange"
        elif isinstance(verification.property, (Even, Odd)):
            kind = "reflection"
        return (PropertyResidual("equality", evidence.residual, "zero", kind),)
    if isinstance(evidence, SignedConservationEvidence):
        return (PropertyResidual("conservation", evidence.residual, "zero", "conservation"),)
    return ()


def search_property_witnesses(
    verification: PropertyVerification,
    *,
    candidates: Mapping[str, tuple[ExactCoordinate, ...]] | None = None,
    max_points: int = 256,
    accept: Callable[[PolynomialWitness], bool] | None = None,
) -> PropertyWitnessSearch:
    """Search each unresolved residual over its explicit independent coordinates.

    An optional acceptance predicate can reject candidates and continue.
    Budget is per residual. Boundary values restrict candidate coordinates to
    their prescribed values. Conservation residuals containing dependent fields
    require separate model expansion and are not searched here. Derivative
    witnesses need admissible local variation; exchange witnesses need both
    original and transformed points. Reflection also requires both points. No witness alone disproves a physical law.
    """
    if max_points < 1:
        msg = "Witness search budget must be positive."
        raise ValueError(msg)
    if verification.status == "proven":
        return PropertyWitnessSearch(verification, reason="Property already proven.")
    grid = dict(candidates or {})
    if not grid.keys() <= verification.independent:
        msg = "Witness candidates must concern independent coordinates."
        raise ValueError(msg)
    if any(not isinstance(value, (int, Fraction)) for values in grid.values() for value in values):
        msg = "Witness coordinates must be integers or Fractions."
        raise TypeError(msg)
    if isinstance(verification.property, BoundaryValue):
        for name, value in verification.property.at:
            grid[name] = (value,) if name not in grid or value in grid[name] else ()
    obligations = _obligations(verification)
    if not obligations:
        return PropertyWitnessSearch(verification, reason="No supported residual evidence.")
    if any(
        not set(term) <= verification.independent
        for obligation in obligations
        for term in obligation.polynomial.coefficients
    ):
        return PropertyWitnessSearch(verification, reason="Residual requires dependent quantity expansion.")
    return PropertyWitnessSearch(
        verification,
        tuple(
            (
                obligation,
                find_polynomial_witness(
                    obligation.polynomial,
                    obligation.requirement,
                    independent=verification.independent,
                    assumptions=dict(verification.assumptions),
                    candidates=grid,
                    max_points=max_points,
                    accept=accept,
                ),
            )
            for obligation in obligations
        ),
    )
