"""Read-only projection of realised scalar computational plans onto bond hypotheses."""

import dataclasses
import typing

from bilt._backend._python import PYTHON_BACKEND
from bilt.core._evaluation_context import EvaluationContext
from bilt.core._evaluation_request import EvaluationRequest
from bilt.core._structural_analysis._causalization_block_solver._backend import CausalizationStructuralAnalyzer
from bilt.core._structural_analysis._plan import AnalysisPlan
from bilt.core._structural_analysis._qualified_block import QualifiedBlock
from bilt.symbolic._domains import Domain

from ._bond_elements import discover_bond_elements

if typing.TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from bilt._backend import Backend
    from bilt.core._structural_analysis._qualified_block import QualifiedPlan
    from bilt.core._system._implementation import Implementation

    from ._bond_elements import BondElementCandidate, BondElementDiscovery
    from ._power_ports import PowerPortCandidate

type QuantityStatus = typing.Literal["supplied", "computed", "coupled", "outside_plan"]
type CausalHint = typing.Literal["effort_produced", "flow_produced", "undetermined"]


@dataclasses.dataclass(frozen=True, slots=True)
class ProjectedBlock:
    """Original validated block, with no per-equation direction implied for coupled blocks."""

    index: int
    inputs: frozenset[str]
    outputs: frozenset[str]
    equations: tuple[str, ...]
    is_coupled: bool


@dataclasses.dataclass(frozen=True, slots=True)
class PlanQuantity:
    """A quantity's availability and its producing block, if any."""

    name: str
    status: QuantityStatus
    block: ProjectedBlock | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class BondPortProjection:
    """A candidate port with request-specific availability and tentative causality."""

    port: PowerPortCandidate
    effort: PlanQuantity
    flow: PlanQuantity
    causal_hint: CausalHint


@dataclasses.dataclass(frozen=True, slots=True)
class BondElementProjection:
    """Plan coverage of an element; coverage alone is not a numerical audit."""

    element: BondElementCandidate
    ports: tuple[BondPortProjection, ...]
    used_source_equations: frozenset[str]
    missing_quantities: frozenset[str]

    @property
    def certificate_available(self) -> bool:
        """Whether all power-identity factors are supplied or planned."""
        return not self.missing_quantities


@dataclasses.dataclass(frozen=True, slots=True)
class BondPlanProjection:
    """Inferred physical elements annotated with the selected computation."""

    discovery: BondElementDiscovery
    supplied: frozenset[str]
    targets: tuple[str, ...]
    blocks: tuple[ProjectedBlock, ...]
    elements: tuple[BondElementProjection, ...]


def _blocks(plan: AnalysisPlan | QualifiedPlan) -> tuple[ProjectedBlock, ...]:
    if isinstance(plan, AnalysisPlan):
        return tuple(
            ProjectedBlock(
                index,
                block.inputs,
                block.outputs,
                tuple(operation.__bilt_name__ for operation in block.operations),
                block.is_cyclic,
            )
            for index, block in enumerate(plan.blocks)
        )
    return tuple(
        ProjectedBlock(
            index, block.inputs, frozenset(block.unknowns), tuple(row.label for row in block.rows), is_coupled=True
        )
        if isinstance(block, QualifiedBlock)
        else ProjectedBlock(
            index,
            block.inputs,
            frozenset({block.output}),
            (block.prefix + block.source.__bilt_name__,),
            is_coupled=False,
        )
        for index, block in enumerate(plan.blocks)
    )


def _quantity(name: str, supplied: frozenset[str], producers: Mapping[str, ProjectedBlock]) -> PlanQuantity:
    if name in supplied:
        return PlanQuantity(name, "supplied")
    if (block := producers.get(name)) is not None:
        return PlanQuantity(name, "coupled" if block.is_coupled else "computed", block)
    return PlanQuantity(name, "outside_plan")


def _causal_hint(effort: PlanQuantity, flow: PlanQuantity, equations: frozenset[str]) -> CausalHint:
    # Only a direct, selected constitutive equation establishes a local
    # production direction. Do not orient a bond from availability alone.
    effort_produced = (
        effort.status == "computed"
        and effort.block is not None
        and bool(equations.intersection(effort.block.equations))
    )
    flow_produced = (
        flow.status == "computed" and flow.block is not None and bool(equations.intersection(flow.block.equations))
    )
    if effort_produced and not flow_produced and flow.status in ("supplied", "computed"):
        return "effort_produced"
    if flow_produced and not effort_produced and effort.status in ("supplied", "computed"):
        return "flow_produced"
    return "undetermined"


def _project_element(
    element: BondElementCandidate,
    supplied: frozenset[str],
    producers: Mapping[str, ProjectedBlock],
    selected_equations: frozenset[str],
) -> BondElementProjection:
    equations = frozenset(item.equation for item in element.certificate.multipliers)
    ports: list[BondPortProjection] = []
    for port in element.ports:
        if port.effort is None or port.flow is None:
            continue
        effort = _quantity(port.effort, supplied, producers)
        flow = _quantity(port.flow, supplied, producers)
        ports.append(BondPortProjection(port, effort, flow, _causal_hint(effort, flow, equations)))
    required = {name for term in element.certificate.residual.coefficients for name in term}
    return BondElementProjection(
        element, tuple(ports), equations & selected_equations, frozenset(required - supplied - producers.keys())
    )


def project_plan_blocks(
    implementation: Implementation,
    supplied: frozenset[str],
    targets: tuple[str, ...],
    backend: Backend,
) -> tuple[ProjectedBlock, ...]:
    """Reuse the selected realised scalar plan, without introducing extra targets."""
    if not targets:
        message = "Bond-plan projection requires at least one output."
        raise ValueError(message)
    declarations = implementation._port_declarations  # noqa: SLF001
    if unknown := (supplied | set(targets)) - declarations.keys():
        message = f"Unknown projection quantities: {sorted(unknown)}."
        raise ValueError(message)
    missing = tuple(target for target in targets if target not in supplied)
    blocks: tuple[ProjectedBlock, ...] = ()
    if missing:
        request = EvaluationRequest(missing[0], dict.fromkeys(sorted(supplied), Domain.scalar()))
        with EvaluationContext():
            analyser = implementation.analyser_for(backend)
            if len(missing) == 1:
                case = analyser.analyse(request)
            elif isinstance(analyser, CausalizationStructuralAnalyzer):
                case = analyser.analyse_many(request, missing)
            else:
                message = "This analyser does not support joint projection."
                raise NotImplementedError(message)
        if case.analysis_plan is None:
            message = "The realised case does not retain structural plan provenance."
            raise NotImplementedError(message)
        blocks = _blocks(case.analysis_plan)
    return blocks


def project_bond_plan(
    implementation: Implementation,
    *,
    inputs: Iterable[str],
    outputs: str | tuple[str, ...],
    backend: Backend = PYTHON_BACKEND,
) -> BondPlanProjection:
    """Plan from scalar input names, then annotate inferred root-scope elements.

    Uses the existing analyser and successful realisation, without executing
    the case or extending its targets. Joint requests must admit one joint
    plan; no independent-route fallback is performed. The inferred elements
    remain hypotheses. Certificate availability is structural, not a claim
    that the supplied values satisfy the equations.
    """
    supplied = frozenset(inputs)
    targets = (outputs,) if isinstance(outputs, str) else tuple(dict.fromkeys(outputs))
    blocks = project_plan_blocks(implementation, supplied, targets, backend)
    discovery = discover_bond_elements(implementation)
    producers = {name: block for block in blocks for name in block.outputs}
    selected = frozenset(equation for block in blocks for equation in block.equations)
    elements = tuple(_project_element(element, supplied, producers, selected) for element in discovery.elements)
    return BondPlanProjection(discovery, supplied, targets, blocks, elements)
