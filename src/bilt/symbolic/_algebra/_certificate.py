"""Exact constant-coefficient certificates for polynomial residuals."""

import typing
from fractions import Fraction

if typing.TYPE_CHECKING:
    from collections.abc import Mapping

    from bilt.symbolic._algebra._polynomial import Monomial


def _subtract_multiple[K](target: dict[K, Fraction], source: Mapping[K, Fraction], factor: Fraction) -> None:
    for key, value in source.items():
        updated = target.get(key, Fraction()) - factor * value
        if updated:
            target[key] = updated
        else:
            target.pop(key, None)


def _reduce(
    row: dict[Monomial, Fraction],
    weights: dict[str, Fraction],
    basis: dict[Monomial, tuple[dict[Monomial, Fraction], dict[str, Fraction]]],
) -> None:
    """Eliminate leading monomials using exact arithmetic, retaining provenance."""
    while row:
        pivot = min(row)
        if pivot not in basis:
            return
        polynomial, provenance = basis[pivot]
        factor = row[pivot] / polynomial[pivot]
        _subtract_multiple(row, polynomial, factor)
        _subtract_multiple(weights, provenance, factor)


def polynomial_certificate(
    residuals: Mapping[str, dict[Monomial, Fraction]], coefficients: Mapping[Monomial, Fraction]
) -> dict[str, Fraction] | None:
    """Find a constant-coefficient combination equal to the target polynomial."""
    basis: dict[Monomial, tuple[dict[Monomial, Fraction], dict[str, Fraction]]] = {}
    for name, residual in sorted(residuals.items()):
        row = dict(residual)
        weights = {name: Fraction(1)}
        _reduce(row, weights, basis)
        if row:
            basis[min(row)] = (row, weights)
    target = dict(coefficients)
    weights: dict[str, Fraction] = {}
    _reduce(target, weights, basis)
    if target:
        return None
    return {name: -weight for name, weight in weights.items()}


