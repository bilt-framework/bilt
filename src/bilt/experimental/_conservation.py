"""Common scalar conservation candidates, certificates, coverage and assessment."""

import dataclasses
import math
import typing

from bilt._backend._python import PYTHON_BACKEND
from bilt.symbolic._algebra._lifted_invariants import EquationMultiplier, LiftedInvariant
from bilt.units.dimensions import POWER

from ._bond_elements import BondCandidateBudgetError, discover_bond_elements
from ._bond_plan import project_plan_blocks
from ._evaluation import collect_operating_values
from ._homogeneous_invariants import discover_homogeneous_invariants
from ._invariant_evaluation import evaluate_balance

if typing.TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from fractions import Fraction

    from bilt._backend import Backend
    from bilt.core._system._implementation import Implementation
    from bilt.symbolic._algebra._polynomial import Monomial, Polynomial
    from bilt.units import Dimension

    from ._bond_plan import ProjectedBlock
    from ._invariant_evaluation import BalanceEvaluation

type BalanceEvidence = typing.Literal["homogeneous", "bond"]
type BalanceKey = tuple[tuple[Monomial, Fraction], ...]


@dataclasses.dataclass(frozen=True, slots=True)
class ConservationBalance:
    """An exact boundary identity, not necessarily a physical conservation law."""

    dimension: Dimension
    certificate: LiftedInvariant
    evidence: BalanceEvidence

    @property
    def required(self) -> frozenset[str]:
        """All factors needed to evaluate the residual."""
        return frozenset(name for term in self.certificate.residual.coefficients for name in term)


@dataclasses.dataclass(frozen=True, slots=True)
class ConservationDiscovery:
    """Root-scope symbolic identities and explicit exclusions, reusable across requests."""

    implementation: Implementation
    boundary_ports: frozenset[str]
    balances: tuple[ConservationBalance, ...]
    skipped_equations: dict[str, str]
    bond_limitation: str | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class ConservationCheck:
    """An exact identity and its numerical assessment."""

    balance: ConservationBalance
    evaluation: BalanceEvaluation


@dataclasses.dataclass(frozen=True, slots=True)
class ConservationAssessment:
    """Operating-point checks without treating symbolic validity as physical evidence."""

    discovery: ConservationDiscovery
    checks: tuple[ConservationCheck, ...]


@dataclasses.dataclass(frozen=True, slots=True)
class BalanceCoverage:
    """Factors available within one plan and additional factors needed to assess a balance."""

    balance: ConservationBalance
    supplied: frozenset[str]
    computed: frozenset[str]
    missing: frozenset[str]

    @property
    def complete(self) -> bool:
        """All factors are available structurally, not necessarily numerically valid."""
        return not self.missing


@dataclasses.dataclass(frozen=True, slots=True)
class ConservationPlan:
    """Read-only projection onto a selected computational plan."""

    discovery: ConservationDiscovery
    targets: tuple[str, ...]
    blocks: tuple[ProjectedBlock, ...]
    coverage: tuple[BalanceCoverage, ...]

    @property
    def additional_targets(self) -> frozenset[str]:
        """Missing factors, not a guarantee that these are computable."""
        return frozenset(name for item in self.coverage for name in item.missing)


def _key(polynomial: Polynomial) -> BalanceKey:
    """Deduplicate scalar multiples without altering the retained exact certificate."""
    terms = sorted(polynomial.coefficients.items())
    scale = terms[0][1]
    return tuple((term, coefficient / scale) for term, coefficient in terms)


def _bond_balances(
    implementation: Implementation, boundary: frozenset[str]
) -> tuple[tuple[ConservationBalance, ...], str | None]:
    try:
        discovery = discover_bond_elements(implementation)
    except BondCandidateBudgetError as error:
        return (), str(error)
    balances = tuple(ConservationBalance(POWER, element.certificate, "bond") for element in discovery.elements)
    return tuple(balance for balance in balances if balance.required <= boundary), None


def discover_conservation(
    implementation: Implementation,
    *,
    dimension: Dimension | None = None,
    boundary_ports: frozenset[str] | None = None,
    include_bond_elements: bool = True,
) -> ConservationDiscovery:
    """Discover exact scalar boundary identities using existing symbolic analyses.

    Constant-coefficient and recognised monomial-multiplier certificates share
    one representation. Deduplicate scalar multiples; do not discard distinct
    identities based on names or assume every identity is a conservation law.
    No nested, tensor, dynamic, or complete polynomial ideal analysis.
    """
    homogeneous = discover_homogeneous_invariants(implementation, dimension=dimension, boundary_ports=boundary_ports)
    balances = [
        ConservationBalance(
            invariant.dimension,
            LiftedInvariant(
                invariant.identity.residual,
                tuple(
                    EquationMultiplier(name, (), coefficient)
                    for name, coefficient in invariant.identity.source_coefficients.items()
                ),
            ),
            "homogeneous",
        )
        for invariant in homogeneous.identities
    ]
    limitation = None
    if include_bond_elements and (dimension is None or dimension == POWER):
        lifted, limitation = _bond_balances(implementation, homogeneous.boundary_ports)
        balances.extend(lifted)
    unique: dict[tuple[Dimension, BalanceKey], ConservationBalance] = {}
    for balance in balances:
        unique.setdefault((balance.dimension, _key(balance.certificate.residual)), balance)
    return ConservationDiscovery(
        implementation, homogeneous.boundary_ports, tuple(unique.values()), homogeneous.skipped_equations, limitation
    )


def assess_conservation(  # noqa: PLR0913
    discovery: ConservationDiscovery,
    inputs: Mapping[str, object],
    *,
    observations: Mapping[str, object] | None = None,
    backend: Backend = PYTHON_BACKEND,
    rtol: float = 1e-9,
    compute_missing: bool = True,
) -> ConservationAssessment:
    """Assess the same certified balances at an operating point.

    Use existing joint/fallback evaluation for missing factors when enabled.
    With compute_missing=False, no additional plan or evaluation is requested.
    Observations are never fed into the solver. A zero computed residual is
    not independent physical validation.
    """
    if not math.isfinite(rtol) or rtol < 0:
        message = "Relative tolerance must be finite and nonnegative."
        raise ValueError(message)
    implementation = discovery.implementation
    required = {name for balance in discovery.balances for name in balance.required}
    values, sources, errors = collect_operating_values(
        implementation, inputs, required, observations, backend, compute_missing=compute_missing
    )
    checks = tuple(
        ConservationCheck(
            balance,
            evaluate_balance(
                implementation,
                balance.dimension,
                balance.certificate.residual,
                values,
                sources=sources,
                errors=errors,
                rtol=rtol,
            ),
        )
        for balance in discovery.balances
    )
    return ConservationAssessment(discovery, checks)


def project_conservation_plan(
    discovery: ConservationDiscovery,
    *,
    inputs: Iterable[str],
    outputs: str | tuple[str, ...],
    backend: Backend = PYTHON_BACKEND,
) -> ConservationPlan:
    """Assess structural coverage without solving or expanding the requested plan."""
    supplied = frozenset(inputs)
    targets = (outputs,) if isinstance(outputs, str) else tuple(dict.fromkeys(outputs))
    blocks = project_plan_blocks(discovery.implementation, supplied, targets, backend)
    computed = frozenset(name for block in blocks for name in block.outputs)
    coverage = tuple(
        BalanceCoverage(
            balance, balance.required & supplied, balance.required & computed, balance.required - supplied - computed
        )
        for balance in discovery.balances
    )
    return ConservationPlan(discovery, targets, blocks, coverage)
