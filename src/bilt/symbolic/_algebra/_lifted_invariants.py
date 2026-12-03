"""Exact elimination after explicitly selected monomial multiplication."""

import dataclasses
import typing

from bilt.symbolic._algebra._invariants import discover_polynomial_invariants
from bilt.symbolic._algebra._polynomial import Polynomial

if typing.TYPE_CHECKING:
    from collections.abc import Sequence
    from fractions import Fraction

    from bilt.symbolic._algebra._polynomial import Monomial


@dataclasses.dataclass(frozen=True, slots=True)
class EquationMultiplier:
    """One source equation multiplied by a rational coefficient and monomial."""

    equation: str
    factors: Monomial
    coefficient: Fraction


@dataclasses.dataclass(frozen=True, slots=True)
class LiftedInvariant:
    """An exact polynomial consequence with replayable multipliers."""

    residual: Polynomial
    multipliers: tuple[EquationMultiplier, ...]


def discover_lifted_invariants(
    equations: Sequence[tuple[str, Monomial, Polynomial]],
    allowed: frozenset[Monomial],
    *,
    max_degree: int = 4,
    max_terms: int = 256,
    max_equations: int = 32,
) -> tuple[LiftedInvariant, ...]:
    """Multiply selected residuals and reuse the existing exact elimination.

    The caller chooses multipliers and establishes dimensional compatibility.
    No arbitrary multiplier search, division, or general ideal membership.
    """
    lifted: list[tuple[str, Polynomial]] = []
    for index, (_, factors, polynomial) in enumerate(equations):
        product = Polynomial(
            {tuple(sorted((*term, *factors))): coefficient for term, coefficient in polynomial.coefficients.items()}
        )
        if product.degree > max_degree or len(product.coefficients) > max_terms:
            message = "Lifted polynomial exceeds the configured degree or term budget."
            raise ValueError(message)
        lifted.append((str(index), product))
    return tuple(
        LiftedInvariant(
            result.residual,
            tuple(
                EquationMultiplier(equations[int(label)][0], equations[int(label)][1], weight)
                for label, weight in result.source_coefficients.items()
            ),
        )
        for result in discover_polynomial_invariants(lifted, allowed, max_equations=max_equations)
    )
