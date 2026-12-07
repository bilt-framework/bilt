"""Recognise restricted algebraic bond-element patterns in scalar models."""

import dataclasses
import itertools
import typing

from bilt.symbolic._algebra._lifted_invariants import discover_lifted_invariants
from bilt.units.dimensions import POWER

from ._homogeneous_invariants import _monomial_dimension
from ._model_residuals import scalar_polynomial_residuals
from ._power_ports import discover_power_ports

if typing.TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from fractions import Fraction

    from bilt.core._system._implementation import Implementation
    from bilt.symbolic._algebra._lifted_invariants import LiftedInvariant
    from bilt.symbolic._algebra._polynomial import Monomial, Polynomial
    from bilt.units import Dimension

    from ._power_ports import PowerPortCandidate, PowerPortDiscovery

type ElementKind = typing.Literal["GY", "TF", "0", "1"]
type Equation = tuple[str, Polynomial]
type Lift = tuple[str, Monomial, Polynomial]

_TWO_TERMS = 2
_MIN_JUNCTION_PORTS = 3


class BondCandidateBudgetError(ValueError):
    """The bounded bond recognition search cannot cover this implementation."""


@dataclasses.dataclass(frozen=True, slots=True)
class BondElementCandidate:
    """An algebraic element hypothesis and exact power-balance certificate."""

    kind: ElementKind
    ports: tuple[PowerPortCandidate, ...]
    certificate: LiftedInvariant


@dataclasses.dataclass(frozen=True, slots=True)
class BondElementDiscovery:
    """Candidate elements, original power-port hypotheses and exclusions."""

    elements: tuple[BondElementCandidate, ...]
    power_ports: PowerPortDiscovery
    skipped_equations: dict[str, str]


@dataclasses.dataclass(frozen=True, slots=True)
class _Proportionality:
    equation: Equation
    factor: Monomial
    coefficient: Fraction


def _proportionalities(
    equations: Sequence[Equation], lhs: str, rhs: str, excluded: frozenset[str]
) -> tuple[_Proportionality, ...]:
    """Match lhs = coefficient * optional_symbol * rhs, independent of equation orientation."""
    matches: list[_Proportionality] = []
    for name, polynomial in equations:
        coefficients = polynomial.coefficients
        if len(coefficients) != _TWO_TERMS or (lhs,) not in coefficients:
            continue
        term = next(key for key in coefficients if key != (lhs,))
        if len(term) not in (1, _TWO_TERMS) or term.count(rhs) != 1:
            continue
        factor = tuple(port for port in term if port != rhs)
        if any(port in excluded for port in factor):
            continue
        matches.append(_Proportionality((name, polynomial), factor, -coefficients[term] / coefficients[(lhs,)]))
    return tuple(matches)


def _certificate(
    lifts: Sequence[Lift], ports: tuple[PowerPortCandidate, ...], dimensions: Mapping[str, Dimension]
) -> LiftedInvariant | None:
    allowed: frozenset[Monomial] = frozenset(port.factors for port in ports)
    # No dimensionful polynomial coefficients have been retained. Validate
    # each lifted term against power before combining residuals.
    for _, factors, polynomial in lifts:
        if any(_monomial_dimension((*term, *factors), dimensions) != POWER for term in polynomial.coefficients):
            return None
    for result in discover_lifted_invariants(lifts, allowed):
        coefficients = result.residual.coefficients
        if coefficients.keys() == allowed and len({abs(value) for value in coefficients.values()}) == 1:
            return result
    return None


def _two_port_candidates(
    kind: ElementKind,
    first: PowerPortCandidate,
    second: PowerPortCandidate,
    equations: Sequence[Equation],
    dimensions: Mapping[str, Dimension],
) -> tuple[BondElementCandidate, ...]:
    e1, f1 = first.effort, first.flow
    e2, f2 = second.effort, second.flow
    if e1 is None or f1 is None or e2 is None or f2 is None or set(first.factors) & set(second.factors):
        return ()
    excluded = frozenset((*first.factors, *second.factors))
    patterns = ((e1, f2, f1), (e2, f1, f2)) if kind == "GY" else ((e1, e2, f1), (f2, f1, e2))
    (lhs1, rhs1, mult1), (lhs2, rhs2, mult2) = patterns
    left = _proportionalities(equations, lhs1, rhs1, excluded)
    right = _proportionalities(equations, lhs2, rhs2, excluded)
    candidates: list[BondElementCandidate] = []
    for a, b in itertools.product(left, right):
        if a.equation[0] == b.equation[0] or (a.factor, a.coefficient) != (b.factor, b.coefficient):
            continue
        lifts = ((a.equation[0], (mult1,), a.equation[1]), (b.equation[0], (mult2,), b.equation[1]))
        ports = (first, second)
        certificate = _certificate(lifts, ports, dimensions)
        if certificate is not None and len(set(certificate.residual.coefficients.values())) == _TWO_TERMS:
            candidates.append(BondElementCandidate(kind, ports, certificate))
    return tuple(candidates)


def _junction_candidates(
    equation: Equation,
    candidates: Sequence[PowerPortCandidate],
    dimensions: Mapping[str, Dimension],
) -> tuple[BondElementCandidate, ...]:
    name, polynomial = equation
    coefficients = polynomial.coefficients
    if len(coefficients) < _MIN_JUNCTION_PORTS or any(len(term) != 1 for term in coefficients):
        return ()
    if len({abs(value) for value in coefficients.values()}) != 1:
        return ()
    fields = {term[0] for term in coefficients}
    elements: list[BondElementCandidate] = []
    # A shared declared symbol represents equal effort (0) or equal flow (1).
    # Demand explicit product evidence for each branch; don't infer wiring
    # solely because two fields have compatible dimensions.
    for kind in ("0", "1"):
        groups: dict[str, list[PowerPortCandidate]] = {}
        for candidate in candidates:
            common, other = (candidate.effort, candidate.flow) if kind == "0" else (candidate.flow, candidate.effort)
            if common is not None and other in fields and (candidate.product_equations or candidate.identity_equations):
                groups.setdefault(common, []).append(candidate)
        for common, group in sorted(groups.items()):
            ports = tuple(group)
            if {port for candidate in ports for port in candidate.factors if port != common} != fields:
                continue
            certificate = _certificate(((name, (common,), polynomial),), ports, dimensions)
            if certificate is not None:
                element_kind: ElementKind = "0" if kind == "0" else "1"
                elements.append(BondElementCandidate(element_kind, ports, certificate))
    return tuple(elements)


def discover_bond_elements(implementation: Implementation, *, max_candidates: int = 64) -> BondElementDiscovery:
    """Identify restricted GY/TF and shared-symbol junction hypotheses.

    Each result includes an exact power identity derived with monomial
    multipliers. Roles and orientations remain hypotheses, and alternative
    matches are retained. No dynamic states or hierarchical topology inferred.
    """
    discovery = discover_power_ports(implementation)
    if max_candidates < 1 or len(discovery.candidates) > max_candidates:
        message = "Power-port candidate budget exceeded or invalid."
        raise BondCandidateBudgetError(message)
    declarations = implementation._port_declarations  # noqa: SLF001
    dimensions = {name: declaration.dimensionality for name, declaration in declarations.items()}
    groups, skipped = scalar_polynomial_residuals(implementation)
    equations: list[Equation] = []
    for dimension, residuals in groups.items():
        for name, polynomial in residuals:
            if any(_monomial_dimension(term, dimensions) != dimension for term in polynomial.coefficients):
                skipped[name] = "Monomial dimensions require dimensionful coefficients."
                continue
            equations.append((name, polynomial))
    elements: list[BondElementCandidate] = []
    candidates = discovery.candidates
    for first, second in itertools.combinations(candidates, _TWO_TERMS):
        elements.extend(_two_port_candidates("GY", first, second, equations, dimensions))
        elements.extend(_two_port_candidates("TF", first, second, equations, dimensions))
        # A symbolic transformer ratio may have been declared in either direction.
        elements.extend(_two_port_candidates("TF", second, first, equations, dimensions))
    for equation in equations:
        elements.extend(_junction_candidates(equation, candidates, dimensions))
    return BondElementDiscovery(tuple(elements), discovery, skipped)
