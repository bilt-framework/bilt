"""Shared extraction of direct, scalar-compatible, dimensioned equation residuals."""

import typing

from bilt.core._dimensional_analysis import dimensionality_of
from bilt.core._equation import BasicEquation
from bilt.symbolic._algebra._expr_ops import subtract
from bilt.symbolic._algebra._polynomial import PolynomialAnalysisError, as_polynomial
from bilt.units._errors import BiltDimensionalityError

if typing.TYPE_CHECKING:
    from bilt.core._system._implementation import Implementation
    from bilt.symbolic._algebra._polynomial import Polynomial
    from bilt.units import Dimension


def scalar_polynomial_residuals(
    implementation: Implementation,
    *,
    dimension: Dimension | None = None,
    max_degree: int = 4,
    max_terms: int = 256,
) -> tuple[dict[Dimension, list[tuple[str, Polynomial]]], dict[str, str]]:
    """Collect compatible residuals by actual dimension; report unsupported components."""
    declarations = implementation._port_declarations  # noqa: SLF001
    dimensions = {port: declaration.dimensionality for port, declaration in declarations.items()}
    groups: dict[Dimension, list[tuple[str, Polynomial]]] = {}
    skipped: dict[str, str] = {}
    for name, component in implementation._components.items():  # noqa: SLF001
        if name in implementation._gradient_equation_names:  # noqa: SLF001
            skipped[name] = "Gradient-derived equation is not independent verification evidence."
            continue
        if not isinstance(component, BasicEquation) or component.__bilt_sub_systems__:
            skipped[name] = "Not a direct primitive equation."
            continue
        tree = component.__bilt_equation_tree__
        if not tree.is_equality or any(
            port not in declarations or declarations[port].absolute or declarations[port].over_a_domain
            for port in component.__bilt_parameters__
        ):
            skipped[name] = "Not a declared relative scalar-compatible equality."
            continue
        residual = subtract(tree.left, tree.right)
        try:
            actual = dimensionality_of(residual, dimensions)
            if actual is None:
                skipped[name] = "Residual dimension is unknown."
                continue
            if dimension is not None and actual != dimension:
                continue
            # Check both sides before normalising their difference.
            as_polynomial(tree.left, max_degree=max_degree, max_terms=max_terms)
            as_polynomial(tree.right, max_degree=max_degree, max_terms=max_terms)
            polynomial = as_polynomial(residual, max_degree=max_degree, max_terms=max_terms)
        except (BiltDimensionalityError, NotImplementedError, PolynomialAnalysisError) as error:
            skipped[name] = str(error)
            continue
        groups.setdefault(actual, []).append((name, polynomial))
    return groups, skipped
