"""Validate pointwise property violations against reconstructed model points."""

from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Literal

from bilt.core._mathematical_properties import BoundaryValue, Bounds, Conservation, NonNegative, Symmetry
from bilt.core._point_admissibility import assess_exact_point

if TYPE_CHECKING:
    from collections.abc import Mapping

    from bilt.core._point_admissibility import PointAdmissibility
    from bilt.core._property_matching import MathematicalProperty
    from bilt.core._property_verification import PropertyVerification
    from bilt.core._system._implementation import Implementation


@dataclass(frozen=True, slots=True)
class PointCounterexample:
    """A conditional pointwise violation, or an explicitly unresolved candidate."""

    status: Literal["violated", "not_violated", "unknown"]
    point: PointAdmissibility | None = None
    exchanged: PointAdmissibility | None = None
    residual: Fraction | None = None
    reason: str | None = None


def _point_residual(property_: MathematicalProperty[str], values: Mapping[str, Fraction]) -> Fraction | None:
    """Return a violating residual, or None when the point satisfies the property."""
    if isinstance(property_, NonNegative):
        value = values[property_.quantity]
        return value if value < 0 else None
    if isinstance(property_, Bounds):
        value = values[property_.quantity]
        if property_.lower is not None and value < property_.lower:
            return value - property_.lower
        if property_.upper is not None and value > property_.upper:
            return property_.upper - value
        return None
    if isinstance(property_, BoundaryValue):
        residual = values[property_.quantity] - property_.equals
        return residual if residual else None
    if isinstance(property_, Conservation):
        residual = sum((weight * values[name] for name, weight in property_.terms), Fraction())
        return residual if residual else None
    return None


def validate_point_counterexample(
    implementation: Implementation,
    verification: PropertyVerification,
    coordinates: Mapping[str, int | Fraction],
) -> PointCounterexample:
    """Independently replay equations and test the expected property at a point.

    Coordinates must equal the verified independent boundary. A symmetry
    violation requires a second feasible point with exchanged coordinates.
    Derivative properties require a separate local-neighbourhood certificate.
    Only the equations and recorded sign assumptions are validated here;
    physical applicability and other domain restrictions remain conditional.
    """
    property_ = verification.property
    if coordinates.keys() != verification.independent:
        msg = "Counterexample coordinates must match the independent boundary."
        raise ValueError(msg)
    if verification.status == "proven":
        return PointCounterexample("unknown", reason="Property already proven.")
    if not isinstance(property_, (NonNegative, Bounds, BoundaryValue, Conservation, Symmetry)):
        return PointCounterexample("unknown", reason="Property requires derivative validation.")
    if isinstance(property_, BoundaryValue) and any(coordinates.get(name) != value for name, value in property_.at):
        return PointCounterexample("unknown", reason="Point does not satisfy prescribed boundary coordinates.")
    assumptions = dict(verification.assumptions)
    point = assess_exact_point(implementation, coordinates, assumptions=assumptions)
    if point.status != "admissible":
        return PointCounterexample("unknown", point, reason="Candidate is not a certified feasible point.")
    if isinstance(property_, Symmetry):
        return _validate_exchange(implementation, verification, point, property_)
    residual = _point_residual(property_, dict(point.values))
    return PointCounterexample("not_violated" if residual is None else "violated", point, residual=residual)


def _validate_exchange(
    implementation: Implementation,
    verification: PropertyVerification,
    point: PointAdmissibility,
    property_: Symmetry[str],
) -> PointCounterexample:
    first, second = property_.exchange
    declarations = implementation.system.__bilt_port_declarations__
    coordinates = dict(point.coordinates)
    if (
        first not in coordinates
        or second not in coordinates
        or declarations[first].dimensionality != declarations[second].dimensionality
    ):
        return PointCounterexample("unknown", point, reason="Exchange requires dimensionally compatible coordinates.")
    coordinates[first], coordinates[second] = coordinates[second], coordinates[first]
    exchanged = assess_exact_point(implementation, coordinates, assumptions=dict(verification.assumptions))
    if exchanged.status != "admissible":
        return PointCounterexample("unknown", point, exchanged, reason="Exchanged point is not certified feasible.")
    residual = dict(point.values)[property_.quantity] - dict(exchanged.values)[property_.quantity]
    return PointCounterexample("violated" if residual else "not_violated", point, exchanged, residual)
