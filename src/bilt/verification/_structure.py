"""Discover exact scalar polynomial structure before proposing physical meanings."""

from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

from bilt._base_error import BiltError
from bilt._preview import require_preview
from bilt.core._mathematical_properties import DifferentialIdentity
from bilt.core._property_expansion import expand_property_quantities
from bilt.symbolic._algebra._polynomial import Polynomial, PolynomialAnalysisError, as_polynomial
from bilt.symbolic._algebra._sign import analyze_polynomial_sign

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from bilt.core._physical_theory import PhysicalTheory
    from bilt.core._quantity_kind import QuantityKind
    from bilt.core._system._implementation import Implementation
    from bilt.symbolic._algebra._sign import SignAnalysis, SignAssumption
    from bilt.units import Dimension


@dataclass(frozen=True, slots=True)
class ExpandedQuantity:
    """Exact polynomial in coherent scalar magnitudes, with its source equations."""

    name: str
    dimension: Dimension
    kind: QuantityKind | None
    polynomial: Polynomial
    source_equations: frozenset[str]


@dataclass(frozen=True, slots=True)
class DifferentialStructure:
    """A nonzero derivative and all exact, dimensionally compatible field matches."""

    quantity: str
    wrt: str
    dimension: Dimension
    derivative: Polynomial
    matches: tuple[str, ...]
    coordinate_degrees: tuple[int, ...]
    response_dimension: Dimension
    response: Polynomial
    response_matches: tuple[str, ...]
    response_sign: SignAnalysis
    source_equations: frozenset[str]

    @property
    def quadratic(self) -> bool:
        """A nonzero homogeneous quadratic in wrt, holding other coordinates fixed."""
        return self.coordinate_degrees == (2,)


@dataclass(frozen=True, slots=True)
class StructureReport:
    """Conditional discoveries over one explicitly supplied independent boundary."""

    independent: frozenset[str]
    assumptions: tuple[tuple[str, SignAssumption], ...]
    quantities: tuple[ExpandedQuantity, ...]
    derivatives: tuple[DifferentialStructure, ...]
    skipped: tuple[tuple[str, str], ...]


def _differentiate(polynomial: Polynomial, wrt: str) -> Polynomial:
    coefficients = {}
    for term, coefficient in polynomial.coefficients.items():
        power = term.count(wrt)
        if power:
            reduced = list(term)
            reduced.remove(wrt)
            coefficients[tuple(reduced)] = coefficient * power
    return Polynomial(coefficients)


def _matches(
    polynomial: Polynomial, dimension: Dimension, quantities: tuple[ExpandedQuantity, ...]
) -> tuple[str, ...]:
    if polynomial.is_zero:
        return ()
    return tuple(
        quantity.name
        for quantity in quantities
        if quantity.dimension == dimension and quantity.polynomial == polynomial
    )


def _discover_derivative(
    quantity: ExpandedQuantity,
    coordinate: ExpandedQuantity,
    quantities: tuple[ExpandedQuantity, ...],
    assumptions: Mapping[str, SignAssumption],
) -> DifferentialStructure | None:
    wrt = coordinate.name
    derivative = _differentiate(quantity.polynomial, wrt)
    if derivative.is_zero:
        return None
    response = _differentiate(derivative, wrt)
    dimension = quantity.dimension / coordinate.dimension
    response_dimension = dimension / coordinate.dimension
    return DifferentialStructure(
        quantity.name,
        wrt,
        dimension,
        derivative,
        _matches(derivative, dimension, quantities),
        tuple(sorted({term.count(wrt) for term in quantity.polynomial.coefficients})),
        response_dimension,
        response,
        _matches(response, response_dimension, quantities),
        analyze_polynomial_sign(response, assumptions),
        quantity.source_equations,
    )


def _expand(
    implementation: Implementation, selected: frozenset[str], boundary: frozenset[str]
) -> tuple[tuple[ExpandedQuantity, ...], tuple[tuple[str, str], ...]]:
    declarations = implementation.system.__bilt_port_declarations__
    quantities = []
    skipped = []
    for name in sorted(selected):
        declaration = declarations[name]
        if declaration.absolute or declaration.over_a_domain:
            skipped.append((name, "Not a relative scalar-compatible quantity."))
            continue
        if name in boundary:
            polynomial = Polynomial({(name,): Fraction(1)})
            sources = frozenset()
        else:
            try:
                (expanded,) = expand_property_quantities(implementation, (name,), boundary)
                polynomial = as_polynomial(expanded.expression)
                sources = expanded.source_equations
            except (BiltError, PolynomialAnalysisError, NotImplementedError) as error:
                skipped.append((name, str(error)))
                continue
        quantities.append(
            ExpandedQuantity(name, declaration.dimensionality, declaration.quantity_kind, polynomial, sources)
        )
    return tuple(quantities), tuple(skipped)


def infer_structure(  # noqa: PLR0913
    implementation: Implementation,
    *,
    independent: frozenset[str],
    scope: frozenset[str] | None = None,
    assumptions: Mapping[str, SignAssumption] | None = None,
    max_fields: int = 32,
    preview: bool = False,
) -> StructureReport:
    """Discover derivatives, field matches, homogeneity and response signs.

    Uses the existing conservative local scalar polynomial expansion and exact
    rational coefficients. Does not insert equations, assume independence,
    establish feasibility or infer physical applicability. Unexpanded fields
    are reported. The bounded search does not include unselected quantities
    or implicit, nonlinear, tensor or nonpolynomial expansions.
    """
    require_preview("mathematical_verification", enabled=preview)
    declarations = implementation.system.__bilt_port_declarations__
    boundary = frozenset(independent)
    selected = frozenset(declarations) if scope is None else frozenset(scope)
    signs = dict(assumptions or {})
    if not boundary or not boundary <= selected or not selected <= declarations.keys():
        msg = "Require a nonempty declared independent boundary contained in the selected scope."
        raise ValueError(msg)
    if not signs.keys() <= boundary or any(value not in ("nonnegative", "nonpositive") for value in signs.values()):
        msg = "Sign assumptions must concern independent coordinates and use supported signs."
        raise ValueError(msg)
    if max_fields < 1 or len(selected) > max_fields:
        msg = "Structure discovery field budget exceeded."
        raise ValueError(msg)
    if any(declarations[name].absolute or declarations[name].over_a_domain for name in boundary):
        msg = "Independent coordinates must be relative scalar-compatible quantities."
        raise ValueError(msg)
    quantities, skipped = _expand(implementation, selected, boundary)
    derivatives = tuple(
        result
        for quantity in quantities
        if quantity.name not in boundary
        for coordinate in quantities
        if coordinate.name in boundary
        if (result := _discover_derivative(quantity, coordinate, quantities, signs)) is not None
    )
    return StructureReport(boundary, tuple(sorted(signs.items())), quantities, derivatives, skipped)


def reconstruct_potential(
    report: StructureReport, *, conjugate: str, wrt: str, preview: bool = False
) -> Polynomial:
    """Integrate an expanded scalar conjugate, choosing zero at wrt=0.

    The result is in coherent magnitudes with dimension [conjugate]*[wrt].
    This formal reference choice is not a claim that zero lies in the
    physical domain. No equation is inserted; arbitrary functions of the
    held coordinates are excluded by the chosen zero-reference condition.
    """
    require_preview("mathematical_verification", enabled=preview)
    if wrt not in report.independent:
        msg = "Integration coordinate must belong to the independent boundary."
        raise ValueError(msg)
    for quantity in report.quantities:
        if quantity.name == conjugate:
            return Polynomial(
                {
                    tuple(sorted((*term, wrt))): coefficient / (term.count(wrt) + 1)
                    for term, coefficient in quantity.polynomial.coefficients.items()
                }
            )
    msg = "Conjugate quantity is not available in the expanded scope."
    raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class PhysicalInterpretation:
    """Candidate role binding, not a proof of the theory or its applicability."""

    theory: PhysicalTheory
    bindings: tuple[tuple[QuantityKind, str], ...]
    structure: DifferentialStructure
    source_equations: frozenset[str]


def _compatible_binding(kind: QuantityKind, quantity: ExpandedQuantity) -> bool:
    return quantity.dimension == kind.dimension and (quantity.kind is None or quantity.kind == kind)


def _interpret(  # noqa: C901
    theory: PhysicalTheory,
    identity: DifferentialIdentity[QuantityKind],
    report: StructureReport,
) -> tuple[PhysicalInterpretation, ...]:
    # Initial scope: a quadratic potential, one coordinate and one independent
    # response coefficient. Other theory expectations are not silently proved.
    if len(identity.held_constant) != 1 or len(report.independent) != 2:  # noqa: PLR2004
        return ()
    (response_kind,) = identity.held_constant
    kinds = (identity.quantity, identity.wrt, identity.equals, response_kind)
    if len(set(kinds)) != len(kinds):
        return ()
    quantities = {quantity.name: quantity for quantity in report.quantities}
    candidates = []
    for structure in report.derivatives:
        if not structure.quadratic:
            continue
        for conjugate in structure.matches:
            if conjugate in report.independent:
                continue
            for response in structure.response_matches:
                if response not in report.independent - {structure.wrt}:
                    continue
                names = (structure.quantity, structure.wrt, conjugate, response)
                if len(set(names)) != len(names):
                    continue
                if all(_compatible_binding(kind, quantities[name]) for kind, name in zip(kinds, names, strict=True)):
                    sources = structure.source_equations | quantities[conjugate].source_equations
                    candidates.append(
                        PhysicalInterpretation(theory, tuple(zip(kinds, names, strict=True)), structure, sources)
                    )
    return tuple(candidates)


def infer_physics(
    report: StructureReport, *, theories: Iterable[PhysicalTheory], preview: bool = False
) -> tuple[PhysicalInterpretation, ...]:
    """Suggest interpretations supported by a quadratic differential structure.

    Match dimensions, exact gradient and response identities, and any already
    declared kinds. Retain ambiguous candidates. No name-based guessing,
    applicability assertions, assumed signs or model edits. Only theories
    containing the supported differential template are considered; remaining
    theory expectations must be checked separately.
    """
    require_preview("mathematical_verification", enabled=preview)
    return tuple(
        candidate
        for theory in theories
        for property_ in theory.properties
        if isinstance(property_, DifferentialIdentity)
        for candidate in _interpret(theory, property_, report)
    )
