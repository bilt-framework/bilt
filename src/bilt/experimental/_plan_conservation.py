"""Inspect conservation coverage of an ordinary accepted computational plan."""

import dataclasses
import typing

from bilt._backend._python import PYTHON_BACKEND
from bilt.core._equation import BasicEquation
from bilt.core._evaluation_context import EvaluationContext
from bilt.core._evaluation_request import EvaluationRequest
from bilt.core._structural_analysis._causalization_block_solver._backend import CausalizationStructuralAnalyzer
from bilt.core._structural_analysis._plan import AnalysisPlan
from bilt.core._structural_analysis._realize import retain_analysis_plan
from bilt.symbolic._domains import Domain
from bilt.units.dimensions import POWER

from ._bond_elements import discover_bond_elements
from ._homogeneous_invariants import _monomial_dimension, discover_homogeneous_invariants
from ._model_residuals import scalar_polynomial_residuals
from ._symbolic_invariants import polynomial_certificate

if typing.TYPE_CHECKING:
    from collections.abc import Collection, Mapping
    from fractions import Fraction

    from bilt._backend import Backend, BackendCase
    from bilt.core._system._implementation import Implementation
    from bilt.symbolic._algebra._polynomial import Monomial, Polynomial
    from bilt.units import Dimension


@dataclasses.dataclass(frozen=True, slots=True)
class PlanInvariantCoverage:
    """Availability and equation evidence are separate, not a runtime guarantee."""

    dimension: Dimension
    residual: Polynomial
    origin: str
    required_ports: frozenset[str]
    missing_ports: frozenset[str]
    source_equations: frozenset[str]
    missing_source_equations: frozenset[str]
    proof: typing.Literal["source_certificate_covered", "alternative_certificate", "not_established"]
    alternative_weights: dict[str, Fraction]

    @property
    def coverage(self) -> typing.Literal["complete", "partial", "absent"]:
        if not self.missing_ports:
            return "complete"
        if self.missing_ports == self.required_ports:
            return "absent"
        return "partial"


@dataclasses.dataclass(frozen=True, slots=True)
class PlanConservationReport:
    """Inspection of one accepted local plan, before numerical execution."""

    plan: AnalysisPlan
    targets: tuple[str, ...]
    selected_equations: frozenset[str]
    checks: tuple[PlanInvariantCoverage, ...]
    skipped_equations: dict[str, str]

    @property
    def available_ports(self) -> frozenset[str]:
        return self.plan.inputs | frozenset(step.output for step in self.plan.steps)


@dataclasses.dataclass(frozen=True, slots=True)
class _Reference:
    dimension: Dimension
    residual: Polynomial
    origin: str
    sources: frozenset[str]


def _references(implementation: Implementation) -> tuple[tuple[_Reference, ...], dict[str, str]]:
    homogeneous = discover_homogeneous_invariants(implementation)
    bonds = discover_bond_elements(implementation)
    references = tuple(
        _Reference(item.dimension, item.identity.residual, "homogeneous", frozenset(item.identity.source_coefficients))
        for item in homogeneous.identities
    ) + tuple(
        _Reference(
            POWER,
            item.certificate.residual,
            item.kind,
            frozenset(multiplier.equation for multiplier in item.certificate.multipliers),
        )
        for item in bonds.elements
    )
    return references, homogeneous.skipped_equations | bonds.skipped_equations


def _selected_residuals(
    implementation: Implementation, selected: frozenset[str]
) -> dict[Dimension, dict[str, dict[Monomial, Fraction]]]:
    dimensions = {
        name: declaration.dimensionality
        for name, declaration in implementation._port_declarations.items()  # noqa: SLF001
    }
    groups, _ = scalar_polynomial_residuals(implementation)
    return {
        dimension: {
            name: dict(poly.coefficients)
            for name, poly in equations
            if name in selected
            and all(_monomial_dimension(term, dimensions) == dimension for term in poly.coefficients)
        }
        for dimension, equations in groups.items()
    }


def _coverage(
    reference: _Reference,
    available: frozenset[str],
    selected: frozenset[str],
    residuals: Mapping[Dimension, dict[str, dict[Monomial, Fraction]]],
) -> PlanInvariantCoverage:
    required = frozenset(port for term in reference.residual.coefficients for port in term)
    missing = reference.sources - selected
    proof: typing.Literal["source_certificate_covered", "alternative_certificate", "not_established"]
    weights: dict[str, Fraction] = {}
    if not missing:
        proof = "source_certificate_covered"
    else:
        alternative = polynomial_certificate(residuals.get(reference.dimension, {}), reference.residual.coefficients)
        proof = "not_established" if alternative is None else "alternative_certificate"
        weights = alternative or {}
    return PlanInvariantCoverage(
        reference.dimension,
        reference.residual,
        reference.origin,
        required,
        required - available,
        reference.sources,
        missing,
        proof,
        weights,
    )


def _local_case(
    implementation: Implementation,
    input_ports: Collection[str],
    targets: tuple[str, ...],
    backend: Backend,
    *,
    score: typing.Callable[[BackendCase], tuple[int, ...]] | None = None,
) -> tuple[AnalysisPlan, BackendCase | None]:
    declarations = implementation._port_declarations  # noqa: SLF001
    names = set(input_ports) | set(targets)
    if unknown := names - declarations.keys():
        message = f"Unknown plan ports: {sorted(unknown)}."
        raise ValueError(message)
    if any(declarations[name].over_a_domain for name in names):
        message = "Plan conservation inspection currently supports scalar requests."
        raise ValueError(message)
    missing = tuple(target for target in targets if target not in input_ports)
    request = EvaluationRequest(
        output=missing[0] if missing else targets[0], input_domains=dict.fromkeys(input_ports, Domain.scalar())
    )
    if not missing:
        return AnalysisPlan(request, ()), None
    # Use a fresh instance of the normal analyser so the diagnostic does not
    # change its matching history or the implementation's root plan cache.
    analyser = CausalizationStructuralAnalyzer(tuple(implementation._components.values()), backend)  # noqa: SLF001
    with EvaluationContext(), retain_analysis_plan():
        case = (
            analyser.analyse(request)
            if len(missing) == 1 and score is None
            else analyser.analyse_many(request, missing, score=score)
        )
    if case.analysis_plan is None:
        message = "Qualified cross-boundary plans are not yet supported by conservation inspection."
        raise NotImplementedError(message)
    return case.analysis_plan, case


def inspect_plan_conservation(
    implementation: Implementation,
    input_ports: Collection[str],
    outputs: tuple[str, ...],
    *,
    backend: Backend = PYTHON_BACKEND,
) -> PlanConservationReport:
    """Compile an ordinary local scalar plan and inspect it without executing it.

    Use the existing single/joint planner, not an expanded conservation solve.
    A complete source certificate means the selected original equations imply
    the identity, not that isolation, lowering or execution are formally
    verified. Missing certificate sources are not disproof: try the existing
    exact constant-coefficient verifier on the selected equations as well.
    Joint planning failures are reported rather than switching to independent
    plans. Hierarchical and tensor conservation coverage is not established.
    """
    targets = tuple(dict.fromkeys(outputs))
    if not targets:
        message = "Specify at least one requested output."
        raise ValueError(message)
    plan, _ = _local_case(implementation, input_ports, targets, backend)
    references, skipped = _references(implementation)
    return _inspect_plan(implementation, plan, targets, references, skipped)


def _inspect_plan(
    implementation: Implementation,
    plan: AnalysisPlan,
    targets: tuple[str, ...],
    references: tuple[_Reference, ...],
    skipped: dict[str, str],
) -> PlanConservationReport:
    available = plan.inputs | frozenset(step.output for step in plan.steps)
    selected = frozenset(
        step.operation.__bilt_name__
        for step in plan.steps
        if isinstance(step.operation, BasicEquation) and not step.operation.__bilt_sub_systems__
    )
    residuals = _selected_residuals(implementation, selected)
    checks = tuple(_coverage(reference, available, selected, residuals) for reference in references)
    return PlanConservationReport(plan, targets, selected, checks, skipped)
