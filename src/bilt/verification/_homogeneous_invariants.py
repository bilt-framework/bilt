"""Discover dimensionally homogeneous products of declared boundary quantities."""

import dataclasses
import typing

from bilt.symbolic._algebra._invariants import discover_polynomial_invariants
from bilt.units.dimensions import DIMENSIONLESS

from ._model_residuals import scalar_polynomial_residuals

if typing.TYPE_CHECKING:
    from collections.abc import Mapping

    from bilt.core._system._implementation import Implementation
    from bilt.symbolic._algebra._invariants import DiscoveredInvariant
    from bilt.symbolic._algebra._polynomial import Monomial, Polynomial
    from bilt.units import Dimension


@dataclasses.dataclass(frozen=True)
class HomogeneousInvariant:
    """An exact derived relationship with a common physical dimension."""

    dimension: Dimension
    identity: DiscoveredInvariant


@dataclasses.dataclass(frozen=True)
class HomogeneousDiscovery:
    """Derived relationships, selected boundary fields and incomplete coverage."""

    identities: tuple[HomogeneousInvariant, ...]
    boundary_ports: frozenset[str]
    skipped_equations: dict[str, str]


def _monomial_dimension(monomial: Monomial, dimensions: Mapping[str, Dimension]) -> Dimension | None:
    result = DIMENSIONLESS
    for port in monomial:
        dimension = dimensions.get(port)
        if dimension is None:
            return None
        result *= dimension
    return result


def _boundary(implementation: Implementation, boundary_ports: frozenset[str] | None) -> frozenset[str]:
    declarations = implementation.system.__bilt_port_declarations__
    available = frozenset(
        name for name, declaration in declarations.items() if not declaration.absolute and not declaration.over_a_domain
    )
    if boundary_ports is None:
        return frozenset(name for name in available if not declarations[name].dimensionality.is_dimensionless)
    if not boundary_ports <= available:
        message = "Boundary ports must be declared relative scalar-compatible interface fields."
        raise ValueError(message)
    return boundary_ports


def _compatible_polynomials(
    equations: list[tuple[str, Polynomial]],
    dimension: Dimension,
    dimensions: Mapping[str, Dimension],
    skipped: dict[str, str],
) -> list[tuple[str, Polynomial]]:
    # Polynomial coefficients carry coherent magnitudes but not unit metadata.
    # Exclude a whole residual if its monomials need dimensionful coefficients.
    compatible: list[tuple[str, Polynomial]] = []
    for name, poly in equations:
        if any(_monomial_dimension(term, dimensions) != dimension for term in poly.coefficients):
            skipped[name] = "Monomial dimensions require dimensionful coefficients."
            continue
        compatible.append((name, poly))
    return compatible


def discover_homogeneous_invariants(  # noqa: PLR0913
    implementation: Implementation,
    *,
    dimension: Dimension | None = None,
    boundary_ports: frozenset[str] | None = None,
    max_degree: int = 4,
    max_terms: int = 256,
    max_equations: int = 32,
) -> HomogeneousDiscovery:
    """Find exact additive relationships between compatible boundary products.

    Consider only monomials that occur in supported source residuals, not
    arbitrary products of ports. By default exclude dimensionless modifiers
    from the boundary; callers may supply an explicit set of interface fields.
    Group residuals by physical dimension before constant-coefficient
    elimination. This is not a physical conservation proof or a complete
    analysis of nested systems, transforms, or tensors.
    """
    if max_degree < 1 or max_terms < 1 or max_equations < 1:
        message = "Degree, term and equation budgets must be positive."
        raise ValueError(message)
    boundary = _boundary(implementation, boundary_ports)
    dimensions = {
        name: declaration.dimensionality
        for name, declaration in implementation._port_declarations.items()  # noqa: SLF001
    }
    groups, skipped = scalar_polynomial_residuals(
        implementation, dimension=dimension, max_degree=max_degree, max_terms=max_terms
    )
    identities: list[HomogeneousInvariant] = []
    for actual, equations in sorted(groups.items(), key=lambda item: str(item[0])):
        compatible = _compatible_polynomials(equations, actual, dimensions, skipped)
        if len(compatible) > max_equations:
            skipped.update((name, "Equation group budget exceeded.") for name, _ in compatible)
            continue
        allowed = frozenset(
            term
            for _, poly in compatible
            for term in poly.coefficients
            if term and all(port in boundary for port in term)
        )
        identities.extend(
            HomogeneousInvariant(actual, identity)
            for identity in discover_polynomial_invariants(compatible, allowed, max_equations=max_equations)
        )
    return HomogeneousDiscovery(tuple(identities), boundary, skipped)
