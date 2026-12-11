"""Verify a declared signed sum using the existing homogeneous invariant certificates."""

from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import TYPE_CHECKING

from bilt.core._conservation_weights import conservation_weights
from bilt.core._homogeneous_invariants import discover_homogeneous_invariants
from bilt.symbolic._algebra._polynomial import Polynomial

if TYPE_CHECKING:
    from collections.abc import Mapping

    from bilt.core._mathematical_properties import Conservation
    from bilt.core._system._implementation import Implementation
    from bilt.symbolic._algebra._polynomial import Monomial
    from bilt.units import Dimension


@dataclass(frozen=True, slots=True)
class SignedConservationEvidence:
    """Exact source equation certificate and excluded equations."""

    dimension: Dimension
    residual: Polynomial
    equation_weights: Mapping[str, Fraction] | None
    skipped_equations: Mapping[str, str]


def verify_signed_conservation(
    implementation: Implementation, property_: Conservation[str]
) -> SignedConservationEvidence:
    """Prove a nontrivial homogeneous signed sum over relative scalar ports."""
    declarations = implementation.system.__bilt_port_declarations__
    terms: dict[Monomial, Fraction] = {}
    for name, coefficient in property_.terms:
        if name not in declarations:
            msg = "Conservation requires declared interface quantities."
            raise ValueError(msg)
        if not isinstance(coefficient, (int, Fraction)):
            msg = "Conservation weights must be integers or Fractions."
            raise TypeError(msg)
        terms[(name,)] = terms.get((name,), Fraction()) + coefficient
    residual = Polynomial(terms)
    fields = frozenset(term[0] for term in residual.coefficients)
    dimensions = {declarations[name].dimensionality for name in fields}
    if len(dimensions) != 1:
        msg = "Conservation requires a nonzero homogeneous signed sum."
        raise ValueError(msg)
    (dimension,) = dimensions
    discovery = discover_homogeneous_invariants(implementation, dimension=dimension, boundary_ports=fields)
    return SignedConservationEvidence(
        dimension,
        residual,
        conservation_weights(discovery.identities, dimension, residual),
        MappingProxyType(discovery.skipped_equations),
    )
