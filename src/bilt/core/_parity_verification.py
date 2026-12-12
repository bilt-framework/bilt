"""Conditional verification of single-coordinate reflection parity."""

from typing import TYPE_CHECKING

from bilt.core._mathematical_properties import Even
from bilt.core._property_expansion import expand_property_quantities
from bilt.symbolic._algebra._equivalence import PolynomialComparison
from bilt.symbolic._algebra._parity import parity_residual
from bilt.symbolic._algebra._polynomial import as_polynomial

if TYPE_CHECKING:
    from collections.abc import Mapping

    from bilt.core._mathematical_properties import Odd
    from bilt.core._system._implementation import Implementation
    from bilt.symbolic._algebra._sign import SignAssumption


def verify_parity(
    implementation: Implementation,
    property_: Even[str] | Odd[str],
    independent: frozenset[str],
    assumptions: Mapping[str, SignAssumption],
) -> tuple[PolynomialComparison, frozenset[str]]:
    """Compare reflected polynomials on a caller-established symmetric domain."""
    roles = (property_.wrt, *property_.held_constant)
    if independent != frozenset(roles) or len(set(roles)) != len(roles) or property_.quantity in independent:
        msg = "Parity requires distinct dependent and independent roles."
        raise ValueError(msg)
    if property_.wrt in assumptions:
        return PolynomialComparison("unknown", None, "Reflection may not preserve the assumed domain."), frozenset()
    (expanded,) = expand_property_quantities(implementation, (property_.quantity,), independent)
    residual = parity_residual(as_polynomial(expanded.expression), property_.wrt, even=isinstance(property_, Even))
    return PolynomialComparison("identical" if residual.is_zero else "different", residual), expanded.source_equations
