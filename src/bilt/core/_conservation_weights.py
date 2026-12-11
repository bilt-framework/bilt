"""Exact source-equation weights for a homogeneous conservation expectation."""

from fractions import Fraction
from types import MappingProxyType
from typing import TYPE_CHECKING

from bilt.symbolic._algebra._certificate import polynomial_certificate

if TYPE_CHECKING:
    from collections.abc import Mapping

    from bilt.core._homogeneous_invariants import HomogeneousInvariant
    from bilt.symbolic._algebra._polynomial import Polynomial
    from bilt.units import Dimension


def conservation_weights(
    invariants: tuple[HomogeneousInvariant, ...], dimension: Dimension, residual: Polynomial
) -> Mapping[str, Fraction] | None:
    """Compose exact original-equation weights from the discovered basis."""
    balances = tuple(balance.identity for balance in invariants if balance.dimension == dimension)
    weights = polynomial_certificate(
        {str(index): dict(balance.residual.coefficients) for index, balance in enumerate(balances)},
        residual.coefficients,
    )
    if weights is None:
        return None
    certificate: dict[str, Fraction] = {}
    for index, weight in weights.items():
        for name, coefficient in balances[int(index)].source_coefficients.items():
            certificate[name] = certificate.get(name, Fraction()) + weight * coefficient
    return MappingProxyType({name: value for name, value in certificate.items() if value})
