"""Preview equality-based identification of scalar constitutive families."""

from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

from bilt._base_error import BiltError
from bilt._preview import require_preview
from bilt.core._equation import BasicEquation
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
from bilt.core._property_expansion import expand_property_quantities, require_certified_gradient_sources
from bilt.core._symbolic_boundary import substitute_symbols
from bilt.symbolic._algebra._boundary_values import substitute_polynomial_values
from bilt.symbolic._algebra._coefficient_identification import _rows, identify_coefficients
from bilt.symbolic._algebra._equivalence import compare_polynomial_expressions
from bilt.symbolic._algebra._parity import parity_residual
from bilt.symbolic._algebra._polynomial import Polynomial, PolynomialAnalysisError, as_polynomial
from bilt.symbolic._tree import symbol_tree

from ._identification_sign import derivative, property_sign_constraints

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from bilt.core._property_matching import MathematicalProperty
    from bilt.core._system._implementation import Implementation
    from bilt.symbolic._algebra._coefficient_identification import CoefficientSolution
    from bilt.symbolic._algebra._coefficient_sign import CoefficientSignConstraint
    from bilt.symbolic._algebra._polynomial import Monomial
    from bilt.symbolic._algebra._sign import SignAssumption
    from bilt.units import Dimension


@dataclass(frozen=True, slots=True)
class ConstitutiveIdentification:
    """An equality-only solution and explicit coverage of requested properties.

    A unique coefficient vector is not evidence of physical admissibility.
    Sign certificates impose sufficient conditions separately; unchecked laws
    may further restrict the family.
    An absent equality solution indicates unsupported analysis.
    """

    equality_solution: CoefficientSolution | None
    checked_properties: tuple[MathematicalProperty[str], ...] = ()
    unchecked_properties: tuple[MathematicalProperty[str], ...] = ()
    reason: str | None = None
    sign_certificates: tuple[tuple[MathematicalProperty[str], tuple[CoefficientSignConstraint, ...]], ...] = ()
    assumptions: tuple[tuple[str, SignAssumption], ...] = ()
    equality_constraints: tuple[tuple[tuple[Fraction, ...], ...], ...] = ()


def _family(implementation: Implementation, boundary: frozenset[str]) -> dict[str, Polynomial]:
    """Expand and replay the complete family, not merely selected outputs."""
    declared = implementation.system.__bilt_port_declarations__
    declarations = implementation._port_declarations  # noqa: SLF001
    components = implementation._components  # noqa: SLF001
    if declarations.keys() != declared.keys() or any(
        declaration.absolute or declaration.over_a_domain for declaration in declarations.values()
    ):
        msg = "Identification requires local relative scalar-compatible fields."
        raise PolynomialAnalysisError(msg)
    require_certified_gradient_sources(implementation, frozenset(components))
    expanded = expand_property_quantities(implementation, tuple(sorted(declared.keys() - boundary)), boundary)
    expressions = {name: symbol_tree(name) for name in boundary}
    expressions.update((item.quantity, item.expression) for item in expanded)
    for name, component in components.items():
        if not isinstance(component, BasicEquation) or component.__bilt_sub_systems__:
            msg = f"Unsupported constitutive family component {name!r}."
            raise PolynomialAnalysisError(msg)
        tree = component.__bilt_equation_tree__
        if not tree.is_equality:
            msg = f"Unsupported constitutive family relation {name!r}."
            raise PolynomialAnalysisError(msg)
        as_polynomial(tree.left)
        as_polynomial(tree.right)
        comparison = compare_polynomial_expressions(
            substitute_symbols(tree.left, expressions), substitute_symbols(tree.right, expressions)
        )
        if comparison.status != "identical":
            msg = f"Family is not certified over the entire boundary: {name!r}."
            raise PolynomialAnalysisError(msg)
    polynomials = {name: as_polynomial(expression) for name, expression in expressions.items()}
    if any(not set(term) <= boundary for poly in polynomials.values() for term in poly.coefficients):
        msg = "Constitutive family contains unresolved fields."
        raise PolynomialAnalysisError(msg)
    return polynomials


def _subtract(left: Polynomial, right: Polynomial) -> Polynomial:
    terms = dict(left.coefficients)
    for term, value in right.coefficients.items():
        terms[term] = terms.get(term, Fraction()) - value
    return Polynomial(terms)


def _residual(
    dimensions: Mapping[str, Dimension>,
    property_: BoundaryValue[str] | DifferentialIdentity[str] | Symmetry[str] | Even[str] | Odd[str],
    family: Mapping[str, Polynomial],
    independent: frozenset[str],
) -> Polynomial:
    if isinstance(property_, Symmetry):
        coordinates = property_.exchange
    elif isinstance(property_, (DifferentialIdentity, Even, Odd)):
        coordinates = (property_.wrt,)
    else:
        coordinates = tuple(name for name, _ in property_.at)
    roles = (*coordinates, *property_.held_constant)
    if not coordinates or frozenset(roles) != independent or len(set(roles)) != len(roles):
        msg = "Property must specify the complete distinct state boundary; parameters are held fixed implicitly."
        raise ValueError(msg)
    if property_.quantity not in family or property_.quantity in independent:
        msg = "Property requires a declared dependent quantity."
        raise ValueError(msg)
    if isinstance(property_, (Even, Odd)):
        return parity_residual(family[property_.quantity], property_.wrt, even=isinstance(property_, Even))
    if isinstance(property_, DifferentialIdentity):
        if property_.equals not in family or (
            dimensions[property_.quantity] / dimensions[property_.wrt]
            != dimensions[property_.equals]
        ):
            msg = "Differential identity requires dimensionally compatible declared roles."
            raise ValueError(msg)
        return _subtract(derivative(family[property_.quantity], property_.wrt), family[property_.equals])
    if isinstance(property_, Symmetry):
        return _symmetry_residual(dimensions, property_, family[property_.quantity])
    if not isinstance(property_.equals, (int, Fraction)):
        msg = "Boundary values must be exact integers or Fractions."
        raise TypeError(msg)
    return _subtract(
        substitute_polynomial_values(family[property_.quantity], dict(property_.at)),
        Polynomial({(): Fraction(property_.equals)}),
    )


def _symmetry_residual(
    dimensions: Mapping[str, Dimension], property_: Symmetry[str], expression: Polynomial
) -> Polynomial:
    first, second = property_.exchange
    if dimensions[first] != dimensions[second]:
        msg = "Exchanged coordinates must have compatible dimensions."
        raise ValueError(msg)
    swap = {first: second, second: first}
    exchanged = Polynomial(
        {tuple(sorted(swap.get(name, name) for name in term)): value for term, value in expression.coefficients.items()}
    )
    return _subtract(expression, exchanged)


def _conservation_residual(
    dimensions: Mapping[str, Dimension], property_: Conservation[str], family: Mapping[str, Polynomial]
) -> Polynomial:
    weights: dict[str, Fraction] = {}
    for name, weight in property_.terms:
        if name not in family or not isinstance(weight, (int, Fraction)):
            msg = "Conservation requires declared fields and exact rational weights."
            raise ValueError(msg)
        weights[name] = weights.get(name, Fraction()) + weight
    active = {name: weight for name, weight in weights.items() if weight}
    if len({dimensions[name] for name in active}) != 1:
        msg = "Conservation requires a nonzero homogeneous signed sum."
        raise ValueError(msg)
    terms: dict[Monomial, Fraction] = {}
    for name, weight in active.items():
        for term, value in family[name].coefficients.items():
            terms[term] = terms.get(term, Fraction()) + weight * value
    return Polynomial(terms)


def identify_constitutive(  # noqa: PLR0913
    implementation: Implementation,
    properties: Iterable[MathematicalProperty[str]],
    *,
    parameters: frozenset[str],
    independent: frozenset[str],
    assumptions: Mapping[str, SignAssumption] | None = None,
    preview: bool = False,
) -> ConstitutiveIdentification:
    """Identify constant coefficients from supported polynomial equality properties.

    The model must be a complete polynomial family over the disjoint state
    coordinates and coefficient fields. State coordinates vary over a domain
    with nonempty interior; the caller establishes physical applicability
    and admissibility of specified boundary values and coordinate exchanges. All selected parameters
    are held fixed during differentiation. Quantities use coherent units.
    Only affine equalities are solved. Sign properties yield sufficient
    affine constraints separately; their feasibility and exactness are not
    inferred. Unsupported properties are listed as unchecked.
    """
    require_preview("mathematical_verification", enabled=preview)
    requested = tuple(properties)
    parameters = frozenset(parameters)
    independent = frozenset(independent)
    boundary = parameters | independent
    signs = dict(assumptions or {})
    if not signs.keys() <= independent or any(value not in ("nonnegative", "nonpositive") for value in signs.values()):
        msg = "Sign assumptions must be supported signs of independent state coordinates."
        raise ValueError(msg)
    if (
        not parameters
        or parameters & independent
        or not boundary <= implementation.system.__bilt_port_declarations__.keys()
    ):
        msg = "Parameters and independent state coordinates must be disjoint declared fields."
        raise ValueError(msg)
    try:
        family = _family(implementation, boundary)
    except (BiltError, PolynomialAnalysisError, NotImplementedError) as error:
        return ConstitutiveIdentification(None, unchecked_properties=requested, reason=str(error))
    dimensions = {
        name: declaration.dimensionality for name, declaration in implementation.system.__bilt_port_declarations__.items()
    }
    return _identify_family(dimensions, family, requested, parameters, independent, signs)


def _identify_family(  # noqa: C901, PLR0913, PLR0917
    dimensions: Mapping[str, Dimension],
    family: Mapping[str, Polynomial],
    requested: tuple[MathematicalProperty[str], ...],
    parameters: frozenset[str],
    independent: frozenset[str],
    signs: Mapping[str, SignAssumption],
) -> ConstitutiveIdentification:
    checked: list[MathematicalProperty[str]] = []
    unchecked: list[MathematicalProperty[str]] = []
    residuals: list[Polynomial] = []
    certificates: list[tuple[MathematicalProperty[str], tuple[CoefficientSignConstraint, ...]]] = []
    try:
        for property_ in requested:
            if isinstance(property_, Conservation):
                residuals.append(_conservation_residual(dimensions, property_, family))
                checked.append(property_)
                continue
            if isinstance(property_, (Bounds, NonNegative, Monotonicity, Convexity)):
                # A certificate describes sufficient constraints, not solved inequalities.
                try:
                    conditions = property_sign_constraints(
                        property_, family, independent, tuple(sorted(parameters)), signs
                    )
                except PolynomialAnalysisError:
                    unchecked.append(property_)
                else:
                    certificates.append((property_, conditions))
                continue
            if property_.quantity in parameters:
                msg = "A constitutive property must check a dependent quantity, not a parameter."
                raise ValueError(msg)
            if isinstance(property_, (Even, Odd)) and property_.wrt in signs:
                unchecked.append(property_)
                continue
            if isinstance(property_, Symmetry) and signs.get(property_.exchange[0]) != signs.get(property_.exchange[1]):
                unchecked.append(property_)
                continue
            if isinstance(property_, BoundaryValue) and any(
                (signs.get(name) == "nonnegative" and value < 0) or (signs.get(name) == "nonpositive" and value > 0)
                for name, value in property_.at
            ):
                unchecked.append(property_)
                continue
            residuals.append(_residual(dimensions, property_, family, independent))
            checked.append(property_)
        ordered_parameters = tuple(sorted(parameters))
        solution = identify_coefficients(tuple(residuals), ordered_parameters)
        equality_constraints = tuple(_rows(residual, ordered_parameters) for residual in residuals)
    except (BiltError, PolynomialAnalysisError, NotImplementedError) as error:
        return ConstitutiveIdentification(None, unchecked_properties=requested, reason=str(error))
    return ConstitutiveIdentification(
        solution,
        tuple(checked),
        tuple(unchecked),
        sign_certificates=tuple(certificates),
        assumptions=tuple(sorted(signs.items())),
        equality_constraints=equality_constraints,
    )
