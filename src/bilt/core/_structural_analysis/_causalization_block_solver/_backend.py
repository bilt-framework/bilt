__all__ = ["CausalizationStructuralAnalyzer"]

import typing
from itertools import chain

from bilt._native import NativePlanningSession
from bilt.core._errors import BiltAnalysisError, BiltEquationDomainRequirementError
from bilt.core._structural_analysis._causalization_block_solver import _planning as planning
from bilt.core._structural_analysis._causalization_block_solver import _search as search
from bilt.core._structural_analysis._causalization_block_solver._coupling import (
    locally_unsupported_blocks,
    supports_qualified_block,
)
from bilt.core._structural_analysis._causalization_block_solver._errors import (
    BiltExecutionPlanError,
)
from bilt.core._structural_analysis._causalization_block_solver._expand_structure import StructuralExpansion
from bilt.core._structural_analysis._causalization_block_solver._expanded_search import (
    analyse_expanded,
    required_inputs_expanded,
)
from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import (
    FullIncidenceGraph,
)
from bilt.core._structural_analysis._causalization_block_solver._matching import LocalCandidate
from bilt.core._structural_analysis._causalization_block_solver._producer_hints import (
    infer_session_producers,
    preferred_child_boundaries,
)
from bilt.core._structural_analysis._causalization_block_solver._route_cache import (
    invalidate_route_cache,
    route_cache_scope,
)
from bilt.core._structural_analysis._causalization_block_solver._settle_assignments import (
    DeferredChildBoundaryError,
    child_boundary_probe,
    is_child_boundary_probe,
    settlement_route_policy,
)
from bilt.core._structural_analysis._causalization_block_solver._structural_cache import structural_cache_scope
from bilt.core._structural_analysis._causalization_block_solver._structural_scope import StructuralAnalysis
from bilt.core._structural_analysis._causalization_block_solver._structural_validation import (
    validate_request_structure,
)
from bilt.core._structural_analysis._linear_block import BiltLinearBlockError
from bilt.core._structural_analysis._plan import AnalysisPlan, PlanStep
from bilt.core._structural_analysis._realize import (
    BlockRealizationFailure,
    BlockRealizationKey,
    RealizationFailure,
    realize_plan,
)
from bilt.core._sub_system import SubSystemConstituent
from bilt.symbolic._compiler_session import symbolic_compiler_scope

if typing.TYPE_CHECKING:
    from bilt._backend import Backend, BackendCase
    from bilt.core._evaluation_request import EvaluationRequest
    from bilt.core._model_constituent import BiltModelConstituent
    from bilt.core._structural_analysis._causalization_block_solver._structural_validation import ValidatedStructure
    from bilt.core._structural_analysis._plan import PlanBlock
    from bilt.symbolic._domains import Domain


class CausalizationStructuralAnalyzer:
    """Construct plans using matching and dependency decomposition."""

    def __init__(
        self,
        constituents: typing.Collection[BiltModelConstituent],
        backend: Backend,
        *,
        allow_nonlinear: bool = False,
    ) -> None:
        self.backend = backend
        self.allow_nonlinear = allow_nonlinear
        self.full_incidence_graph = (
            constituents.incidence if isinstance(constituents, StructuralAnalysis) else FullIncidenceGraph(constituents)
        )
        self._failures: dict[PlanStep, RealizationFailure] = {}
        # A successful matching is only a starting point for later targets.
        # Structural validation and realisation still run for every request.
        self._last_matching: tuple[frozenset[tuple[str, Domain]], typing.Mapping[str, BiltModelConstituent]] | None = (
            None
        )

    def analyse(self, request: EvaluationRequest) -> BackendCase:
        """Find and realise a plan, sharing request caches across nested analysis."""
        with symbolic_compiler_scope(), structural_cache_scope(), route_cache_scope():
            return self._analyse(request)

    def _analyse(self, request: EvaluationRequest) -> BackendCase:
        """Search within the current request's cache scopes."""
        available = set(request.input_domains)
        session = NativePlanningSession(self.full_incidence_graph.native, list(available))
        structure = validate_request_structure(
            self.full_incidence_graph,
            available,
            request.output,
            session=session,
        )
        expanded = self._preflight(request, structure)
        if expanded is not None:
            return expanded

        signature = frozenset(request.input_domains.items())
        candidates = self._matching_candidates(request, available, structure, signature, session)
        block_failures: dict[BlockRealizationKey, BlockRealizationFailure] = {}
        if structure is not None and len(structure.expansion.contexts) > 1:
            return self._analyse_first_child_matching(request, structure, candidates, block_failures)
        return self._analyse_local(request, candidates, block_failures)

    def _analyse_first_child_matching(
        self,
        request: EvaluationRequest,
        structure: ValidatedStructure,
        candidates: typing.Iterator[typing.Mapping[str, BiltModelConstituent]],
        block_failures: dict[BlockRealizationKey, BlockRealizationFailure],
    ) -> BackendCase:
        """Defer a provisional boundary until the preferred route gets a chance."""
        first = next(candidates, None)
        if first is None:
            return self._analyse_local(request, candidates, block_failures)
        available = set(request.input_domains)
        initial_blocks = None
        last_error: Exception | None = None
        try:
            with child_boundary_probe():
                initial_blocks = planning.plan_blocks(
                    first, available, request.output, backend=self.backend, allow_nonlinear=self.allow_nonlinear
                )
        except DeferredChildBoundaryError, BiltAnalysisError:
            preferred = self._try_preferred_boundaries(request, available, structure, block_failures)
            if isinstance(preferred, (RealizationFailure, BlockRealizationFailure)):
                last_error = preferred.cause
            elif preferred is not None:
                return preferred
        return self._analyse_local(
            request,
            chain((first,), candidates),
            block_failures,
            initial_blocks=initial_blocks,
            last_error=last_error,
        )

    def _analyse_local(
        self,
        request: EvaluationRequest,
        candidates: typing.Iterator[typing.Mapping[str, BiltModelConstituent]],
        block_failures: dict[BlockRealizationKey, BlockRealizationFailure],
        *,
        initial_blocks: tuple[PlanBlock, ...] | None = None,
        last_error: Exception | None = None,
    ) -> BackendCase:
        available = set(request.input_domains)
        for assignments in candidates:
            attempted_routes: set[tuple[tuple[str, frozenset[str] | None], ...]] = set()

            while True:
                try:
                    if initial_blocks is None:
                        blocks = planning.plan_blocks(
                            assignments,
                            available,
                            request.output,
                            backend=self.backend,
                            allow_nonlinear=self.allow_nonlinear,
                        )
                    else:
                        blocks, initial_blocks = initial_blocks, None
                except BiltAnalysisError as error:
                    if last_error is None:
                        last_error = error
                    break

                route = tuple((step.output, step.child_inputs) for block in blocks for step in block.steps)
                if route in attempted_routes:
                    break
                attempted_routes.add(route)

                result = self._realize_candidate(request, assignments, blocks, block_failures)
                if not isinstance(result, (RealizationFailure, BlockRealizationFailure)):
                    return result
                last_error = result.cause
                if self._retry_child(result):
                    continue
                break

        msg = f"Cannot compute {request.output} from available inputs {available}."
        if last_error is not None:
            msg = f"{msg} An execution route was rejected with: {type(last_error).__name__}: {last_error}"
            raise BiltExecutionPlanError(msg) from last_error

        raise BiltExecutionPlanError(msg)

    def _try_preferred_boundaries(
        self,
        request: EvaluationRequest,
        available: set[str],
        structure: ValidatedStructure,
        block_failures: dict[BlockRealizationKey, BlockRealizationFailure],
    ) -> BackendCase | RealizationFailure | BlockRealizationFailure | None:
        """Try one structurally preferred matching before speculative route discovery."""
        session = structure.session
        boundaries = preferred_child_boundaries(structure.expansion, session, request.output)
        if not boundaries:
            return None
        incidence = self.full_incidence_graph
        preferences = search.SessionCandidates(session, preferred=True)
        session = search.start_local_search(incidence, available, request.output, preferences)
        assignments = next(search.candidate_assignments(incidence, session, self._failures), None)
        if assignments is None:
            return None
        try:
            blocks = planning.plan_blocks(
                assignments,
                available,
                request.output,
                backend=self.backend,
                preferred_boundaries=boundaries,
                allow_nonlinear=self.allow_nonlinear,
            )
        except BiltAnalysisError:
            return None
        return self._realize_candidate(request, assignments, blocks, block_failures)

    def _realize_candidate(
        self,
        request: EvaluationRequest,
        assignments: typing.Mapping[str, BiltModelConstituent],
        blocks: tuple[PlanBlock, ...],
        block_failures: dict[BlockRealizationKey, BlockRealizationFailure],
    ) -> BackendCase | RealizationFailure | BlockRealizationFailure:
        """Realise a single-output candidate; leave retry decisions to the caller."""
        result = realize_plan(
            AnalysisPlan(request=request, blocks=blocks),
            self.backend,
            block_failures=block_failures,
            allow_nonlinear=self.allow_nonlinear,
        )
        if isinstance(result, (RealizationFailure, BlockRealizationFailure)):
            # Invalidate dependent parent answers before the next route query.
            invalidate_route_cache()
        else:
            seed = (
                LocalCandidate(assignments.incidence, assignments.pairs())
                if isinstance(assignments, LocalCandidate)
                else dict(assignments)
            )
            self._last_matching = frozenset(request.input_domains.items()), seed
        return result

    def _matching_candidates(
        self,
        request: EvaluationRequest,
        available: set[str],
        structure: ValidatedStructure | None,
        signature: frozenset[tuple[str, Domain]],
        session: NativePlanningSession,
    ) -> typing.Iterator[typing.Mapping[str, BiltModelConstituent]]:
        """Try the last matching before rebuilding the graph for this target.

        Reusing an assignment never bypasses structural validation or plan
        realisation. A failed or incompatible seed resumes the normal search.
        Keep only one successful seed to bound retained state.
        """
        last = self._last_matching
        if last is not None and last[0] == signature:
            assignments = last[1]
            if not self._failures or not any(
                PlanStep(operation=operation, output=name) in self._failures for name, operation in assignments.items()
            ):
                yield (
                    LocalCandidate(assignments.incidence, assignments.pairs(), session=session, seed=True)
                    if isinstance(assignments, LocalCandidate)
                    else assignments
                )

        incidence = self.full_incidence_graph
        self._prepare_child_producers(session, available, request.output, structure)
        preferences = search.SessionCandidates(session, preferred=False)
        candidates = search.start_local_search(incidence, available, request.output, preferences)
        yield from search.candidate_assignments(incidence, candidates, self._failures)

    def analyse_many(self, request: EvaluationRequest, outputs: tuple[str, ...]) -> BackendCase:
        """Choose one matching and realise the union of target dependencies.

        Each target is validated against the *original* supplied-input boundary.
        This opt-in path supports ordinary parent/child plans; callers may
        fall back to separate evaluation when no compatible joint route exists.
        """
        targets = tuple(dict.fromkeys(outputs))
        if not targets or request.output not in targets:
            msg = "Multi-output planning requires a nonempty target set containing the primary output."
            raise ValueError(msg)
        if len(targets) == 1:
            return self.analyse(request)
        with symbolic_compiler_scope(), structural_cache_scope(), route_cache_scope():
            available = set(request.input_domains)
            request_session = NativePlanningSession(self.full_incidence_graph.native, list(available))
            for target in targets:
                structure = validate_request_structure(
                    self.full_incidence_graph, available, target, session=request_session
                )
                if structure is None or locally_unsupported_blocks(structure, target):
                    msg = f"Multi-output planning cannot jointly plan the coupled target {target!r}."
                    raise BiltExecutionPlanError(msg)

            incidence = self.full_incidence_graph
            self._prepare_child_producers(request_session, available, targets[0])
            preferences = search.SessionCandidates(request_session, preferred=False)
            session = search.start_local_search(incidence, available, None, preferences)
            block_failures: dict[BlockRealizationKey, BlockRealizationFailure] = {}
            last_error: Exception | None = None
            # Bound candidate exploration; the existing single-output route
            # remains the correctness-preserving fallback for unsupported sets.
            for index, assignments in enumerate(search.candidate_assignments(incidence, session, self._failures)):
                if index >= 24:  # noqa: PLR2004 - bound joint matching search
                    break
                try:
                    blocks = planning.plan_blocks_many(assignments, available, targets, backend=self.backend)
                except BiltAnalysisError as error:
                    last_error = error
                    continue
                result = realize_plan(
                    AnalysisPlan(request=request, blocks=blocks),
                    self.backend,
                    block_failures=block_failures,
                )
                if isinstance(result, (RealizationFailure, BlockRealizationFailure)):
                    last_error = result.cause
                    invalidate_route_cache()
                    # A joint formulation can fail even when individual routes work.
                    # Do not blacklist its constituents for later requests.
                    continue
                produced = {item.port for item in result.outputs}
                if not set(targets) <= (produced | available):
                    last_error = BiltExecutionPlanError("Joint plan omitted a requested output.")
                    continue
                return result

            msg = f"Cannot jointly plan {targets!r} from supplied inputs {sorted(available)}."
            raise BiltExecutionPlanError(msg) from last_error

    def _preflight(self, request: EvaluationRequest, structure: ValidatedStructure | None) -> BackendCase | None:
        """Keep local requests on their existing path; expand execution only for cross-boundary coupling."""
        if structure is None or not (
            coupled := locally_unsupported_blocks(structure, request.output, allow_nonlinear=self.allow_nonlinear)
        ):
            return None
        if all(supports_qualified_block(block, allow_nonlinear=self.allow_nonlinear) for block in coupled):
            return analyse_expanded(request, structure, self.backend, allow_nonlinear=self.allow_nonlinear)
        outputs = sorted({name for block in coupled for name in block})
        msg = (
            f"Cannot compute {request.output} from available inputs {sorted(request.input_domains)}. "
            f"Execution of coupled blocks is not yet supported by this analyser. "
            f"Required coupled computations: {', '.join(outputs)}."
        )
        raise BiltExecutionPlanError(msg)

    def _retry_child(self, failure: RealizationFailure | BlockRealizationFailure) -> bool:
        """Retry child route discovery, or let matching advance to another candidate."""
        if isinstance(failure, BlockRealizationFailure):
            # The request cache rejects only this block formulation and domains.
            # No individual constituent assignment has been proven invalid.
            return False
        step = failure.failed_plan_step
        if isinstance(failure.cause, BiltEquationDomainRequirementError):
            # Domain mismatch is specific to this request. Try another
            # candidate route, but don't blacklist this equation permanently.
            return False
        if isinstance(step.operation, SubSystemConstituent):
            # Child analysis may have rejected an internal step. Query it again
            # before abandoning this assignment.
            return True
        self._failures[step] = failure
        invalidate_route_cache()
        return False

    def required_inputs_for_target(
        self,
        available: set[str],
        output: str,
    ) -> frozenset[str] | None:
        """Reuse a route query under the current supplied inputs and traversal policy."""
        with symbolic_compiler_scope(), structural_cache_scope(), route_cache_scope() as cache:
            key = self, frozenset(available), output, settlement_route_policy()
            if key not in cache:
                cache[key] = self._required_inputs_for_target(available, output)
            return cache[key]

    def _required_inputs_for_target(self, available: set[str], output: str) -> frozenset[str] | None:
        """Search for route inputs without realising operations."""
        incidence = self.full_incidence_graph
        request_session = NativePlanningSession(incidence.native, list(available))
        self._prepare_child_producers(request_session, available, output)
        preferences = search.SessionCandidates(request_session, preferred=False)
        session = search.start_local_search(incidence, available, output, preferences)
        needs_expanded = False

        for assignments in search.candidate_assignments(incidence, session, self._failures):
            try:
                blocks = planning.plan_blocks(assignments, available, output, backend=self.backend)
            except BiltAnalysisError as error:
                if is_child_boundary_probe():
                    raise DeferredChildBoundaryError from error
                needs_expanded |= isinstance(error.__cause__, BiltLinearBlockError)
                continue

            if output in available:
                return frozenset({output})

            produced = {step.output for block in blocks for step in block.steps}
            return frozenset(
                attribute
                for block in blocks
                for step in block.steps
                for attribute in step.consumed
                if attribute not in produced
            )

        return self._expanded_required_inputs(available, output, request_session) if needs_expanded else None

    def _expanded_required_inputs(
        self, available: set[str], output: str, session: NativePlanningSession
    ) -> frozenset[str] | None:
        if not any(
            isinstance(constituent, SubSystemConstituent) for constituent in self.full_incidence_graph.constituents
        ):
            return None
        try:
            structure = validate_request_structure(self.full_incidence_graph, available, output, session=session)
        except BiltAnalysisError:
            return None
        if structure is None:
            return None
        coupled = locally_unsupported_blocks(structure, output)
        if coupled and all(supports_qualified_block(block) for block in coupled):
            return required_inputs_expanded(structure, output)
        return None

    def _prepare_child_producers(
        self,
        session: NativePlanningSession,
        available: set[str],
        output: str,
        structure: ValidatedStructure | None = None,
    ) -> None:
        """Reuse the validated scope and keep lightweight route queries lazy."""
        if output in available:
            return
        child_count = sum(
            isinstance(constituent, SubSystemConstituent) for constituent in self.full_incidence_graph.constituents
        )
        if child_count == 0:
            return
        if structure is not None:
            infer_session_producers(structure.expansion, session)
            return
        if child_count == 1:
            return
        try:
            expansion = StructuralExpansion(self.full_incidence_graph, available, output, session=session)
            expansion.complete()
            infer_session_producers(expansion, session)
        except BiltAnalysisError:
            # A failed hint must leave the existing execution search available.
            return
