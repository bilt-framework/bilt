"""Certify equation-compatible scalar coordinate neighbourhoods symbolically."""

from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Literal

from bilt._base_error import BiltError
from bilt.core._equation import BasicEquation
from bilt.core._property_expansion import expand_property_quantities, require_certified_gradient_sources
from bilt.core._symbolic_boundary import substitute_symbols
from bilt.symbolic._algebra._boundary_values import substitute_polynomial_values
from bilt.symbolic._algebra._equivalence import compare_polynomial_expressions
from bilt.symbolic._algebra._polynomial import PolynomialAnalysisError, as_polynomial
from bilt.symbolic._differential import has_deferred_gradient

if TYPE_CHECKING:
    from collections.abc import Mapping

    from bilt.core._system._implementation import Implementation
    from bilt.symbolic._algebra._polynomial import Polynomial
    from bilt.symbolic._algebra._sign import SignAssumption


@dataclass(frozen=True, slots=True)
class LocalAdmissibility:
    """Conditional certificate of an open coordinate interval in the equation set."""

    status: Literal["certified", "unknown"]
    coordinates: tuple[tuple[str, Fraction], ...]
    varying: str
    residuals: tuple[tuple[str, Polynomial], ...] = ()
    radius: Fraction | None = None
    reason: str | None = None


def certify_local_coordinate(
    implementation: Implementation,
    coordinates: Mapping[str, int | Fraction],
    *,
    varying: str,
    assumptions: Mapping[str, SignAssumption],
) -> LocalAdmissibility:
    """Certify a two-sided local interval by exact polynomial identities.

    Hold all other independent coordinates fixed. Expand every dependent
    interface field with constant-coefficient isolation, then substitute
    into each traced equation. Every residual must vanish identically along
    the slice. Weak sign assumptions must hold at the centre, and the
    varying coordinate must be interior to its sign domain. The radius
    certifies only the equations and explicit signs, not external physical
    restrictions or all possible solution branches.
    """
    declared = implementation.system.__bilt_port_declarations__
    if (
        varying not in coordinates
        or not coordinates.keys() <= declared.keys()
        or not assumptions.keys() <= coordinates.keys()
    ):
        msg = "Local certification requires declared independent coordinates and one varying coordinate."
        raise ValueError(msg)
    if any(not isinstance(value, (int, Fraction)) for value in coordinates.values()):
        msg = "Local coordinates must be integers or Fractions."
        raise TypeError(msg)
    if any(sign not in ("nonnegative", "nonpositive") for sign in assumptions.values()):
        msg = "Unsupported coordinate sign assumption."
        raise ValueError(msg)
    point = tuple(sorted((name, Fraction(value)) for name, value in coordinates.items()))
    if any(
        (assumptions.get(name) == "nonnegative" and value < 0) or (assumptions.get(name) == "nonpositive" and value > 0)
        for name, value in point
    ):
        return LocalAdmissibility("unknown", point, varying, reason="Centre violates a sign assumption.")
    if varying in assumptions and coordinates[varying] == 0:
        return LocalAdmissibility("unknown", point, varying, reason="Centre is not interior to the sign domain.")
    radius = abs(Fraction(coordinates[varying])) / 2 if varying in assumptions else Fraction(1)
    try:
        residuals = _slice_residuals(implementation, dict(point), varying)
    except (BiltError, PolynomialAnalysisError, NotImplementedError) as error:
        return LocalAdmissibility("unknown", point, varying, reason=str(error))
    if any(not residual.is_zero for _, residual in residuals):
        return LocalAdmissibility(
            "unknown", point, varying, residuals, reason="An equation does not vanish identically on the slice."
        )
    return LocalAdmissibility("certified", point, varying, residuals, radius)


def _slice_residuals(
    implementation: Implementation, coordinates: Mapping[str, Fraction], varying: str
) -> tuple[tuple[str, Polynomial], ...]:
    declarations = implementation._port_declarations  # noqa: SLF001
    components = implementation._components  # noqa: SLF001
    if declarations.keys() != implementation.system.__bilt_port_declarations__.keys() or any(
        declaration.absolute or declaration.over_a_domain for declaration in declarations.values()
    ):
        msg = "Local certification requires declared relative scalar-compatible quantities."
        raise PolynomialAnalysisError(msg)
    require_certified_gradient_sources(implementation, frozenset(components))
    boundary = frozenset(coordinates)
    fixed = {name: value for name, value in coordinates.items() if name != varying}
    expanded = expand_property_quantities(implementation, tuple(sorted(declarations.keys() - boundary)), boundary)
    expressions = {item.quantity: item.expression for item in expanded}
    residuals: list[tuple[str, Polynomial]] = []
    for name, component in sorted(components.items()):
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
        comparison = compare_polynomial_expressions(
            substitute_symbols(tree.left, expressions), substitute_symbols(tree.right, expressions)
        )
        if comparison.residual is None:
            raise PolynomialAnalysisError(comparison.reason)
        residual = substitute_polynomial_values(comparison.residual, fixed)
        if any(not set(term) <= {varying} for term in residual.coefficients):
            msg = "Slice contains unresolved model quantities."
            raise PolynomialAnalysisError(msg)
        residuals.append((name, residual))
    return tuple(residuals)
