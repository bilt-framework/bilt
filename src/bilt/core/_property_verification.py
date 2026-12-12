"""Model-level dispatch and evidence for bound mathematical properties."""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from bilt._base_error import BiltError
from bilt.core._boundary_symmetry import verify_boundary_or_symmetry
from bilt.core._derivative_sign import DerivativeSignVerification, verify_derivative_sign
from bilt.core._differential_verification import verify_differential_identity
from bilt.core._mathematical_properties import (
    BoundaryValue,
    Bounds,
    Conservation,
    Convexity,
    DifferentialIdentity,
    Even,
    Monotonicity,
    NonNegative,
    Odd,
    Symmetry,
)
from bilt.core._parity_verification import verify_parity
from bilt.core._polynomial_bounds import verify_polynomial_bounds
from bilt.core._property_expansion import expand_property_quantities
from bilt.core._signed_conservation import verify_signed_conservation
from bilt.symbolic._algebra._polynomial import PolynomialAnalysisError, as_polynomial
from bilt.symbolic._tree import symbol_tree

if TYPE_CHECKING:
    from collections.abc import Mapping

    from bilt.core._counterexample_search import CounterexampleSearch
    from bilt.core._deferred_gradients import GradientDerivation
    from bilt.core._differential_verification import DifferentialVerification
    from bilt.core._polynomial_bounds import BoundsVerification
    from bilt.core._property_matching import MathematicalProperty
    from bilt.core._signed_conservation import SignedConservationEvidence
    from bilt.core._system._implementation import Implementation
    from bilt.symbolic._algebra._equivalence import PolynomialComparison
    from bilt.symbolic._algebra._sign import SignAssumption

type PropertyEvidence = (
    DifferentialVerification
    | DerivativeSignVerification
    | BoundsVerification
    | PolynomialComparison
    | SignedConservationEvidence
)
type SymbolicPropertyStatus = Literal["proven", "different", "unknown"]
type PropertyStatus = Literal["proven", "different", "unknown", "disproven"]
type EvidenceOrigin = Literal["direct_equations", "gradient_derived", "by_construction", "unavailable"]


@dataclass(frozen=True, slots=True)
class PropertyVerification:
    """Conditional mathematical evidence for a bound property.

    A formal difference is not a counterexample on a feasible physical domain.
    """

    property: MathematicalProperty[str]
    status: PropertyStatus
    independent: frozenset[str]
    assumptions: tuple[tuple[str, SignAssumption], ...]
    source_equations: frozenset[str] = frozenset()
    evidence: PropertyEvidence | None = None
    reason: str | None = None
    evidence_origin: EvidenceOrigin = "unavailable"
    gradient_derivations: tuple[tuple[str, GradientDerivation], ...] = ()
    counterexample: CounterexampleSearch | None = None
    symbolic_status: SymbolicPropertyStatus | None = None


def verify_bound_property(
    implementation: Implementation,
    property_: MathematicalProperty[str],
    *,
    independent: frozenset[str],
    assumptions: Mapping[str, SignAssumption],
) -> PropertyVerification:
    """Check an explicitly bound law without modifying or solving the model.

    The caller establishes scope, admissibility, physical applicability and
    independence. Numerical bounds use coherent magnitudes. Assumptions are
    not inferred from the property being checked. Unsupported checks remain
    unknown, and formal polynomial differences are not physical counterexamples.
    """
    declarations = implementation.system.__bilt_port_declarations__
    if not independent <= declarations.keys() or not assumptions.keys() <= independent:
        msg = "Sign assumptions must concern declared independent coordinates only."
        raise ValueError(msg)
    if any(value not in ("nonnegative", "nonpositive") for value in assumptions.values()):
        msg = "Unsupported sign assumption."
        raise ValueError(msg)
    recorded = tuple(sorted(assumptions.items()))
    try:
        result = _verify(implementation, property_, independent, assumptions, recorded)
        return _classify_evidence(implementation, result)
    except (BiltError, PolynomialAnalysisError, NotImplementedError) as error:
        return PropertyVerification(property_, "unknown", independent, recorded, reason=str(error))


def _classify_evidence(implementation: Implementation, result: PropertyVerification) -> PropertyVerification:
    records = tuple(
        (name, derivation)
        for name in sorted(result.source_equations)
        for derivation in implementation._gradient_derivations.get(name, ())  # noqa: SLF001
    )
    origin: EvidenceOrigin = "unavailable"
    if result.source_equations:
        origin = "gradient_derived" if any(record.source_equations for _, record in records) else "direct_equations"
    property_ = result.property
    if (
        isinstance(property_, DifferentialIdentity)
        and result.status == "proven"
        and any(
            record.independent == result.independent
            and record.wrt == property_.wrt
            and record.gradient.args[0] == symbol_tree(property_.quantity)
            and (
                (record.equation.left == symbol_tree(property_.equals) and record.equation.right == record.gradient)
                or (record.equation.right == symbol_tree(property_.equals) and record.equation.left == record.gradient)
            )
            for _, record in records
        )
    ):
        origin = "by_construction"
    return replace(result, evidence_origin=origin, gradient_derivations=records)


def _verify(  # noqa: C901
    implementation: Implementation,
    property_: MathematicalProperty[str],
    independent: frozenset[str],
    assumptions: Mapping[str, SignAssumption],
    recorded: tuple[tuple[str, SignAssumption], ...],
) -> PropertyVerification:
    if isinstance(property_, DifferentialIdentity):
        return _verify_differential(implementation, property_, independent, recorded)
    if isinstance(property_, Conservation):
        conservation = verify_signed_conservation(implementation, property_)
        weights = conservation.equation_weights
        return PropertyVerification(
            property_,
            "proven" if weights is not None else "unknown",
            independent,
            recorded,
            frozenset(weights or {}),
            conservation,
            None if weights is not None else "No exact conservation certificate found.",
        )
    if isinstance(property_, (Even, Odd)):
        parity, sources = verify_parity(implementation, property_, independent, assumptions)
        return PropertyVerification(
            property_,
            "proven" if parity.status == "identical" else parity.status,
            independent,
            recorded,
            sources,
            parity,
            parity.reason,
        )
    if isinstance(property_, (BoundaryValue, Symmetry)):
        return _verify_equality(implementation, property_, independent, assumptions, recorded)
    if property_.quantity in independent:
        msg = "The checked quantity must be dependent, not assumed."
        raise ValueError(msg)
    if isinstance(property_, (Monotonicity, Convexity)):
        coordinates = (property_.wrt,) if isinstance(property_, Monotonicity) else property_.wrt
        if independent != frozenset((*coordinates, *property_.held_constant)):
            msg = "Derivative property requires its declared independent boundary."
            raise ValueError(msg)
    (expanded,) = expand_property_quantities(implementation, (property_.quantity,), independent)
    result: BoundsVerification | DerivativeSignVerification
    if isinstance(property_, (Bounds, NonNegative)):
        result = verify_polynomial_bounds(as_polynomial(expanded.expression), property_, assumptions)
    else:
        result = verify_derivative_sign(expanded.expression, property_, assumptions)
    reason = result.reason if isinstance(result, DerivativeSignVerification) else None
    return PropertyVerification(
        property_, result.status, independent, recorded, expanded.source_equations, result, reason
    )


def _verify_differential(
    implementation: Implementation,
    property_: DifferentialIdentity[str],
    independent: frozenset[str],
    recorded: tuple[tuple[str, SignAssumption], ...],
) -> PropertyVerification:
    if independent != frozenset((property_.wrt, *property_.held_constant)):
        msg = "Differential identity requires its declared independent boundary."
        raise ValueError(msg)
    evidence = verify_differential_identity(implementation, property_)
    status: PropertyStatus
    if evidence.comparison.status == "identical":
        status = "proven"
    elif evidence.comparison.status == "different":
        status = "different"
    else:
        status = "unknown"
    return PropertyVerification(
        property_, status, independent, recorded, evidence.source_equations, evidence, evidence.comparison.reason
    )


def _verify_equality(
    implementation: Implementation,
    property_: BoundaryValue[str] | Symmetry[str],
    independent: frozenset[str],
    assumptions: Mapping[str, SignAssumption],
    recorded: tuple[tuple[str, SignAssumption], ...],
) -> PropertyVerification:
    coordinates = (
        tuple(name for name, _ in property_.at) if isinstance(property_, BoundaryValue) else property_.exchange
    )
    if independent != frozenset((*coordinates, *property_.held_constant)):
        msg = "Equality property requires its declared independent boundary."
        raise ValueError(msg)
    if property_.quantity in independent:
        msg = "The checked quantity must be dependent, not assumed."
        raise ValueError(msg)
    if isinstance(property_, Symmetry):
        first, second = property_.exchange
        declarations = implementation.system.__bilt_port_declarations__
        if declarations[first].dimensionality != declarations[second].dimensionality:
            msg = "Exchanged coordinates must have compatible dimensions."
            raise ValueError(msg)
        if assumptions.get(first) != assumptions.get(second):
            return PropertyVerification(
                property_, "unknown", independent, recorded, reason="Exchange may not preserve the assumed domain."
            )
    elif any(
        (assumptions.get(name) == "nonnegative" and value < 0) or (assumptions.get(name) == "nonpositive" and value > 0)
        for name, value in property_.at
    ):
        return PropertyVerification(
            property_, "unknown", independent, recorded, reason="Boundary contradicts a sign assumption."
        )
    (expanded,) = expand_property_quantities(implementation, (property_.quantity,), independent)
    evidence = verify_boundary_or_symmetry(expanded.expression, property_)
    status: PropertyStatus = "proven" if evidence.status == "identical" else evidence.status
    return PropertyVerification(
        property_, status, independent, recorded, expanded.source_equations, evidence, evidence.reason
    )
