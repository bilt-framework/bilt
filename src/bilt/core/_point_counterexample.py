"""Validate pointwise property violations against reconstructed model points."""

from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Literal

from bilt.core._mathematical_properties import BoundaryValue, Bounds, Conservation, Even, NonNegative, Odd, Symmetry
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
    reflected: PointAdmissibility | None = None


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
    if isinstance(property_, BoundaryValue):
        residual = values[property_.quantity] - property_.equals
        return residual or None
    if isinstance(property_, Conservation):
        residual = sum((weight * values[name] for name, weight in property_.terms), Fraction())
        return residual or None
    return None


def validate_point_counterexample(
    implementation: Implementation,
    verification: PropertyVerification,
    coordinates: Mapping[str, int | Fraction],
) -> PointCounterexample:
    """Independently replay equations and test the expected property at a point.

    Coordinates must equal the verified independent boundary. A symmetry
    violation requires a second feasible point with exchanged coordinates.
    Parity likewise requires a second feasible reflected point.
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
    if not isinstance(property_, (NonNegative, Bounds, BoundaryValue, Conservation, Symmetry, Even, Odd)):
        return PointCounterexample("unknown", reason="Property requires derivative validation.")
    if isinstance(property_, BoundaryValue) and any(coordinates.get(name) != value for name, value in property_.at):
        return PointCounterexample("unknown", reason="Point does not satisfy prescribed boundary coordinates.")
    assumptions = dict(verification.assumptions)
    point = assess_exact_point(implementation, coordinates, assumptions=assumptions)
    if point.status != "admissible":
        return PointCounterexample("unknown", point, reason="Candidate is not a certified feasible point.")
    return _validate_admissible_point(implementation, verification, point)


def _validate_admissible_point(
    implementation: Implementation,
    verification: PropertyVerification,
    point: PointAdmissibility,
) -> PointCounterexample:
    property_ = verification.property
    if isinstance(property_, Symmetry):
        return _validate_exchange(implementation, verification, point, property_)
    if isinstance(property_, (Even, Odd)):
        return _validate_reflection(implementation, verification, point, property_)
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


def _validate_reflection(
    implementation: Implementation,
    verification: PropertyVerification,
    point: PointAdmissibility,
    property_: Even[str] | Odd[str],
) -> PointCounterexample:
    coordinates = dict(point.coordinates)
    roles = (property_.wrt, *property_.held_constant)
    if set(roles) != coordinates.keys() or len(set(roles)) != len(roles) or property_.quantity in coordinates:
        return PointCounterexample(
            "unknown", point, reason="Reflection requires distinct dependent and independent roles."
        )
    assumptions = dict(verification.assumptions)
    if property_.wrt in assumptions:
        return PointCounterexample("unknown", point, reason="Reflection may not preserve the assumed domain.")
    coordinates[property_.wrt] = -coordinates[property_.wrt]
    reflected = assess_exact_point(implementation, coordinates, assumptions=assumptions)
    if reflected.status != "admissible":
        return PointCounterexample(
            "unknown", point, reason="Reflected point is not certified feasible.", reflected=reflected
        )
    value = dict(point.values)[property_.quantity]
    other = dict(reflected.values)[property_.quantity]
    residual = value - other if isinstance(property_, Even) else value + other
    return PointCounterexample(
        "violated" if residual else "not_violated", point, residual=residual, reflected=reflected
    )
