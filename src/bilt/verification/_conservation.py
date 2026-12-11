"""Discover and verify dimensioned scalar boundary identities."""

import dataclasses
import math
import types
import typing
from fractions import Fraction

from bilt._backend._python import PYTHON_BACKEND
from bilt._preview import require_preview
from bilt.core._balance_evaluation import evaluate_balance
from bilt.core._homogeneous_invariants import _monomial_dimension, discover_homogeneous_invariants
from bilt.core._system._scalar_diagnostics import collect_operating_values
from bilt.symbolic._algebra._certificate import polynomial_certificate
from bilt.symbolic._algebra._polynomial import Polynomial

if typing.TYPE_CHECKING:
    from collections.abc import Mapping

    from bilt._backend import Backend
    from bilt.core._balance_evaluation import BalanceEvaluation
    from bilt.core._homogeneous_invariants import HomogeneousInvariant
    from bilt.core._system._implementation import Implementation
    from bilt.symbolic._algebra._polynomial import Monomial
    from bilt.units import Dimension


@dataclasses.dataclass(frozen=True, slots=True)
class ConservationDiscovery:
    """Exact boundary identities with reported exclusions, not inferred physical laws."""

    implementation: Implementation
    boundary_ports: frozenset[str]
    balances: tuple[HomogeneousInvariant, ...]
    skipped_equations: Mapping[str, str]


@dataclasses.dataclass(frozen=True, slots=True)
class ConservationVerification:
    """An independently specified expected law and an optional exact certificate."""

    discovery: ConservationDiscovery
    dimension: Dimension
    residual: Polynomial
    equation_weights: Mapping[str, Fraction] | None

    @property
    def status(self) -> typing.Literal["proven", "unproven"]:
        """Failure to find a proof does not establish a violation."""
        return "proven" if self.equation_weights is not None else "unproven"


def discover_conservation(
    implementation: Implementation,
    *,
    dimension: Dimension | None = None,
    boundary_ports: frozenset[str] | None = None,
    preview: bool = False,
) -> ConservationDiscovery:
    """Find exact same-dimension polynomial combinations over selected fields.

    Uses direct relative scalar-compatible equalities only. No model evaluation
    or modifications, numerical sampling, or automatic physical-law inference.
    """
    require_preview("mathematical_verification", enabled=preview)
    result = discover_homogeneous_invariants(implementation, dimension=dimension, boundary_ports=boundary_ports)
    return ConservationDiscovery(
        implementation, result.boundary_ports, result.identities, types.MappingProxyType(result.skipped_equations)
    )


def verify_conservation(
    discovery: ConservationDiscovery,
    *,
    dimension: Dimension,
    coefficients: Mapping[Monomial, int | Fraction],
    preview: bool = False,
) -> ConservationVerification:
    """Prove an independently specified law by exact residual combinations.

    The returned weights multiply the original left-minus-right residuals.
    This is not complete polynomial ideal membership.
    """
    require_preview("mathematical_verification", enabled=preview)
    if any(not isinstance(value, (int, Fraction)) for value in coefficients.values()):
        msg = "Expected conservation coefficients must be integers or Fractions."
        raise ValueError(msg)
    residual = Polynomial({term: Fraction(value) for term, value in coefficients.items()})
    declarations = discovery.implementation._port_declarations  # noqa: SLF001
    dimensions = {name: declaration.dimensionality for name, declaration in declarations.items()}
    if residual.is_zero or any(
        not term or not set(term) <= discovery.boundary_ports or _monomial_dimension(term, dimensions) != dimension
        for term in residual.coefficients
    ):
        msg = "Expected law must be nonzero and homogeneous over selected boundary fields."
        raise ValueError(msg)
    balances = tuple(balance.identity for balance in discovery.balances if balance.dimension == dimension)
    weights = polynomial_certificate(
        {str(index): dict(balance.residual.coefficients) for index, balance in enumerate(balances)},
        residual.coefficients,
    )
    certificate: dict[str, Fraction] | None = None
    if weights is not None:
        certificate = {}
        for index, weight in weights.items():
            for name, coefficient in balances[int(index)].source_coefficients.items():
                certificate[name] = certificate.get(name, Fraction()) + weight * coefficient
        certificate = {name: value for name, value in certificate.items() if value}
    return ConservationVerification(
        discovery, dimension, residual, None if certificate is None else types.MappingProxyType(certificate)
    )


def assess_expected_conservation(  # noqa: PLR0913
    verification: ConservationVerification,
    inputs: Mapping[str, object],
    *,
    observations: Mapping[str, object] | None = None,
    backend: Backend = PYTHON_BACKEND,
    rtol: float = 1e-9,
    compute_missing: bool = True,
    preview: bool = False,
) -> BalanceEvaluation:
    """Check the expected law at a point, without making it a model equation.

    Observations are never solver inputs. A satisfied residual at one point
    is not a proof; a violation is an operating-point diagnostic, not proof
    that the supplied values satisfy every original constraint.
    """
    require_preview("mathematical_verification", enabled=preview)
    if not math.isfinite(rtol) or rtol < 0:
        msg = "Relative tolerance must be finite and nonnegative."
        raise ValueError(msg)
    implementation = verification.discovery.implementation
    required = {name for term in verification.residual.coefficients for name in term}
    values, sources, errors = collect_operating_values(
        implementation, inputs, required, observations, backend, compute_missing=compute_missing
    )
    return evaluate_balance(
        implementation, verification.dimension, verification.residual, values, sources=sources, errors=errors, rtol=rtol
    )
