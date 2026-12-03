"""Experimental discovery of possible energy ports from ordinary dimensioned equations.

Dimensions identify possible conjugate roles, not physical connections. An
explicit product or an exact derived identity is stronger algebraic evidence,
but does not establish a bond's orientation or physical interpretation.
"""

import dataclasses
import itertools
import typing

from bilt._backend._python import PYTHON_BACKEND
from bilt._base_error import BiltError
from bilt.units._units import BASE_UNIT_SYSTEM
from bilt.units.dimensions import CURRENT, FORCE, LENGTH, POWER, PRESSURE, TIME, VOLTAGE, VOLUME

from ._evaluation import collect_operating_values, evaluate_scalar_product, lower_scalar_values
from ._homogeneous_invariants import discover_homogeneous_invariants
from ._model_residuals import scalar_polynomial_residuals

if typing.TYPE_CHECKING:
    from collections.abc import Mapping

    from bilt._backend import Backend
    from bilt.core._system._implementation import Implementation
    from bilt.units import Dimension, Quantity

    from ._evaluation import ValueSource
    from ._homogeneous_invariants import HomogeneousDiscovery

type PowerPair = tuple[str, str]

_PAIR_SIZE = 2
# Conventional effort/flow roles, conditional on the interpretation of the ports.
_CONJUGATE_DIMENSIONS = {
    (VOLTAGE, CURRENT): "electrical",
    (FORCE, LENGTH / TIME): "translational",
    (FORCE * LENGTH, TIME**-1): "rotational",
    (PRESSURE, VOLUME / TIME): "hydraulic",
}


@dataclasses.dataclass(frozen=True)
class PowerPortCandidate:
    """An unordered power product, with tentative roles and algebraic evidence."""

    factors: PowerPair
    domain: str | None
    effort: str | None
    flow: str | None
    participating_equations: tuple[str, ...]
    product_equations: tuple[str, ...]
    identity_equations: tuple[str, ...]
    shared_factor_pairs: tuple[PowerPair, ...] = ()

    @property
    def evidence(self) -> typing.Literal["derived_identity", "explicit_product", "dimensional_candidate"]:
        """Strongest available algebraic evidence, not a physical certification."""
        if self.identity_equations:
            return "derived_identity"
        if self.product_equations:
            return "explicit_product"
        return "dimensional_candidate"


@dataclasses.dataclass(frozen=True)
class PowerPortDiscovery:
    """Candidate products and the coverage of the underlying symbolic analysis."""

    candidates: tuple[PowerPortCandidate, ...]
    power_balances: HomogeneousDiscovery


@dataclasses.dataclass(frozen=True)
class PowerPortValue:
    """An evaluated candidate; the sign is algebraic, not a bond direction."""

    candidate: PowerPortCandidate
    power: Quantity | None
    sources: dict[str, ValueSource]
    reason: str | None = None


@dataclasses.dataclass(frozen=True)
class PowerPortAssessment:
    discovery: PowerPortDiscovery
    values: tuple[PowerPortValue, ...]


def _roles(pair: PowerPair, dimensions: Mapping[str, Dimension]) -> tuple[str | None, str | None, str | None]:
    first, second = pair
    for effort, flow in (pair, (second, first)):
        if domain := _CONJUGATE_DIMENSIONS.get((dimensions[effort], dimensions[flow])):
            return domain, effort, flow
    return None, None, None


def _pair_evidence(
    implementation: Implementation, balances: HomogeneousDiscovery
) -> tuple[dict[str, set[str]], dict[PowerPair, set[str]], dict[PowerPair, set[str]]]:
    participation: dict[str, set[str]] = {}
    products: dict[PowerPair, set[str]] = {}
    identities: dict[PowerPair, set[str]] = {}
    groups, _ = scalar_polynomial_residuals(implementation)
    for actual, equations in groups.items():
        for name, polynomial in equations:
            for term in polynomial.coefficients:
                for port in term:
                    participation.setdefault(port, set()).add(name)
                if actual == POWER and len(term) == _PAIR_SIZE:
                    pair = (term[0], term[1])
                    products.setdefault(pair, set()).add(name)
    for invariant in balances.identities:
        for term in invariant.identity.residual.coefficients:
            if len(term) == _PAIR_SIZE:
                pair = (term[0], term[1])
                identities.setdefault(pair, set()).update(invariant.identity.source_coefficients)
    return participation, products, identities


def discover_power_ports(implementation: Implementation) -> PowerPortDiscovery:
    """Find possible conjugate pairs without changing the authored model.

    Consider only relative scalar boundary fields participating in supported
    equations. Known dimensional effort/flow patterns are candidates even
    without an explicit product. Other pairs must occur as power monomials in
    an equation or derived identity and are left without conjugate roles.
    Shared factors are reported rather than choosing an arbitrary pairing.
    """
    balances = discover_homogeneous_invariants(implementation, dimension=POWER)
    participation, products, identities = _pair_evidence(implementation, balances)
    declarations = implementation.system.__bilt_port_declarations__
    dimensions = {port: declarations[port].dimensionality for port in balances.boundary_ports & participation.keys()}
    candidates: list[PowerPortCandidate] = []
    for first, second in itertools.combinations(sorted(dimensions), _PAIR_SIZE):
        if dimensions[first] * dimensions[second] != POWER:
            continue
        pair = (first, second)
        domain, effort, flow = _roles(pair, dimensions)
        direct = tuple(sorted(products.get(pair, set())))
        derived = tuple(sorted(identities.get(pair, set())))
        if domain is None and not direct and not derived:
            continue
        candidates.append(
            PowerPortCandidate(
                pair,
                domain,
                effort,
                flow,
                tuple(sorted(participation[first] | participation[second])),
                direct,
                derived,
            )
        )
    resolved = tuple(
        dataclasses.replace(
            candidate,
            shared_factor_pairs=tuple(
                other.factors
                for other in candidates
                if other.factors != candidate.factors and set(other.factors).intersection(candidate.factors)
            ),
        )
        for candidate in candidates
    )
    return PowerPortDiscovery(resolved, balances)


def _evaluate_candidate(
    implementation: Implementation,
    candidate: PowerPortCandidate,
    values: dict[str, object],
    sources: dict[str, ValueSource],
    errors: Mapping[str, str],
) -> PowerPortValue:
    required = set(candidate.factors)
    provenance = {port: sources[port] for port in sorted(required & sources.keys())}
    if missing := required - values.keys():
        reason = "; ".join(f"{port}: {errors.get(port, 'Missing value.')}" for port in sorted(missing))
        return PowerPortValue(candidate, None, provenance, reason)
    try:
        lowered = lower_scalar_values(implementation, "power port", {port: values[port] for port in required})
        value = evaluate_scalar_product(candidate.factors, lowered) * BASE_UNIT_SYSTEM.coherent_unit(POWER)
    except (BiltError, ArithmeticError, ValueError, TypeError, KeyError, NotImplementedError) as error:
        return PowerPortValue(candidate, None, provenance, str(error))
    return PowerPortValue(candidate, value, provenance)


def assess_power_ports(
    implementation: Implementation,
    inputs: Mapping[str, object],
    *,
    observations: Mapping[str, object] | None = None,
    backend: Backend = PYTHON_BACKEND,
) -> PowerPortAssessment:
    """Evaluate candidate products using the existing acausal evaluation path."""
    discovery = discover_power_ports(implementation)
    required = {port for candidate in discovery.candidates for port in candidate.factors}
    values, sources, errors = collect_operating_values(implementation, inputs, required, observations, backend)
    return PowerPortAssessment(
        discovery,
        tuple(
            _evaluate_candidate(implementation, candidate, values, sources, errors)
            for candidate in discovery.candidates
        ),
    )
