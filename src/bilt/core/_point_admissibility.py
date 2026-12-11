"""Reconstruct and check exact points of supported scalar model equations."""

from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Literal

from bilt._base_error import BiltError
from bilt.core._equation import BasicEquation
from bilt.core._property_expansion import expand_property_quantities, require_certified_gradient_sources
from bilt.symbolic._algebra._boundary_values import substitute_polynomial_values
from bilt.symbolic._algebra._polynomial import PolynomialAnalysisError, as_polynomial
from bilt.symbolic._differential import has_deferred_gradient

if TYPE_CHECKING:
    from collections.abc import Mapping

    from bilt.core._system._implementation import Implementation
    from bilt.symbolic._algebra._sign import SignAssumption
    from bilt.symbolic._tree import Tree


@dataclass(frozen=True, slots=True)
class PointAdmissibility:
    """Exact equation feasibility, not proof of a physical domain or neighbourhood."""

    status: Literal["admissible", "inadmissible", "unknown"]
    coordinates: tuple[tuple[str, Fraction], ...]
    values: tuple[tuple[str, Fraction], ...] = ()
    residuals: tuple[tuple[str, Fraction], ...] = ()
    reason: str | None = None


def _evaluate_exact(expression: Tree, values: Mapping[str, Fraction]) -> Fraction:
    polynomial = as_polynomial(expression)
    if any(not set(term) <= values.keys() for term in polynomial.coefficients):
        msg = "Exact point leaves unresolved model quantities."
        raise PolynomialAnalysisError(msg)
    return substitute_polynomial_values(polynomial, values).coefficients.get((), Fraction())


def assess_exact_point(
    implementation: Implementation,
    coordinates: Mapping[str, int | Fraction],
    *,
    assumptions: Mapping[str, SignAssumption],
) -> PointAdmissibility:
    """Reconstruct dependent quantities and replay every supported equation.

    Only local relative scalar polynomial equalities are supported, using
    coherent magnitudes and constant-coefficient acyclic expansion. Reject
    incomplete coverage rather than certify a subset of equations. The
    checked equations are the implementation's symbolic equations after
    definition-time tracing. Contextual physical restrictions, derivative
    neighbourhoods and alternate symmetry points require separate evidence.
    """
    declared = implementation.system.__bilt_port_declarations__
    if not coordinates.keys() <= declared.keys() or not assumptions.keys() <= coordinates.keys():
        msg = "Point coordinates and sign assumptions must concern declared independent fields."
        raise ValueError(msg)
    if any(not isinstance(value, (int, Fraction)) for value in coordinates.values()):
        msg = "Point coordinates must be integers or Fractions."
        raise TypeError(msg)
    if any(sign not in ("nonnegative", "nonpositive") for sign in assumptions.values()):
        msg = "Unsupported coordinate sign assumption."
        raise ValueError(msg)
    point = tuple(sorted((name, Fraction(value)) for name, value in coordinates.items()))
    if any(
        (assumptions.get(name) == "nonnegative" and value < 0) or (assumptions.get(name) == "nonpositive" and value > 0)
        for name, value in point
    ):
        return PointAdmissibility("inadmissible", point, reason="Point violates an explicit sign assumption.")
    try:
        return _assess(implementation, point)
    except (BiltError, PolynomialAnalysisError, NotImplementedError) as error:
        return PointAdmissibility("unknown", point, reason=str(error))


def _assess(implementation: Implementation, point: tuple[tuple[str, Fraction], ...]) -> PointAdmissibility:
    declarations = implementation._port_declarations  # noqa: SLF001
    components = implementation._components  # noqa: SLF001
    if declarations.keys() != implementation.system.__bilt_port_declarations__.keys() or any(
        declaration.absolute or declaration.over_a_domain for declaration in declarations.values()
    ):
        msg = "Exact point checking requires local declared relative scalar-compatible quantities."
        raise PolynomialAnalysisError(msg)
    require_certified_gradient_sources(implementation, frozenset(components))
    values = dict(point)
    boundary = frozenset(values)
    # Validate both original sides before subtraction or substitution.
    equations: list[tuple[str, BasicEquation]] = []
    for name, component in components.items():
        if (
            not isinstance(component, BasicEquation)
            or component.__bilt_sub_systems__
            or not component.__bilt_equation_tree__.is_equality
            or has_deferred_gradient(component.__bilt_equation_tree__)
        ):
            msg = f"Unsupported equation or component {name!r}."
            raise PolynomialAnalysisError(msg)
        tree = component.__bilt_equation_tree__
        as_polynomial(tree.left)
        as_polynomial(tree.right)
        equations.append((name, component))
    expanded = expand_property_quantities(implementation, tuple(sorted(declarations.keys() - boundary)), boundary)
    for item in expanded:
        values[item.quantity] = _evaluate_exact(item.expression, dict(point))
    residuals = tuple(
        (
            name,
            _evaluate_exact(equation.__bilt_equation_tree__.left, values)
            - _evaluate_exact(equation.__bilt_equation_tree__.right, values),
        )
        for name, equation in sorted(equations, key=lambda item: item[0])
    )
    return PointAdmissibility(
        "inadmissible" if any(value for _, value in residuals) else "admissible",
        point,
        tuple(sorted(values.items())),
        residuals,
    )
