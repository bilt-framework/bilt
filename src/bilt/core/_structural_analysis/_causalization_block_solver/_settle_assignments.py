__all__ = [
    "DeferredChildBoundaryError",
    "PreferredChildBoundaries",
    "child_boundary_probe",
    "is_child_boundary_probe",
    "settle_assignments",
    "settle_assignments_many",
]

import typing
from contextlib import contextmanager
from contextvars import ContextVar

from bilt.core._structural_analysis._causalization_block_solver._errors import BiltOverconstrainedError
from bilt.core._structural_analysis._causalization_block_solver._structural_validation import (
    validate_request_structure,
)
from bilt.core._structural_analysis._plan import PlanStep
from bilt.core._sub_system import SubSystemConstituent

if typing.TYPE_CHECKING:
    import collections.abc

    from bilt._backend._base_backend import Backend
    from bilt.core._model_constituent import BiltModelConstituent


type PreferredChildBoundaries = collections.abc.Mapping[str, frozenset[str]] | None

_child_boundary_probe: ContextVar[bool] = ContextVar("_child_boundary_probe", default=False)


def is_child_boundary_probe() -> bool:
    """Whether the first matching is testing established child routes only."""
    return _child_boundary_probe.get()


@contextmanager
def child_boundary_probe() -> collections.abc.Generator[None]:
    """Defer speculative child search until preference hints have been tried."""
    token = _child_boundary_probe.set(True)
    try:
        yield
    finally:
        _child_boundary_probe.reset(token)


class DeferredChildBoundaryError(Exception):
    """The initial matching needs to consider a child input that is not established."""


def settle_assignments(
    assignments: collections.abc.Mapping[str, BiltModelConstituent],
    available: collections.abc.Set[str],
    backend: Backend,
    *,
    target: str,
    preferred_boundaries: PreferredChildBoundaries = None,
) -> tuple[tuple[PlanStep, ...], frozenset[str]]:
    """Settle the target's dependencies until no more inputs are established.

    After stalling, retain remaining candidate dependencies for explicit cycle
    and unresolved-input checks. A rejected child route is local to this
    candidate input set, not a permanent rejection of the child output.
    Follow the target's dependencies and potential inputs of selected children.
    """
    return _TargetSettlement(
        assignments,
        available,
        backend,
        preferred_boundaries=preferred_boundaries,
    ).settle((target,))


def settle_assignments_many(
    assignments: collections.abc.Mapping[str, BiltModelConstituent],
    available: collections.abc.Set[str],
    backend: Backend,
    *,
    targets: tuple[str, ...],
) -> tuple[tuple[PlanStep, ...], frozenset[str]]:
    """Settle several targets against a single candidate matching.

    Keep established intermediate values and child routes within one settlement
    rather than starting a fresh dependency search for each target.
    """
    return _TargetSettlement(assignments, available, backend).settle(targets)


def _lookup_child_step(
    operation: SubSystemConstituent,
    output: str,
    boundary: collections.abc.Set[str],
    backend: Backend,
) -> PlanStep | None:
    """Find a child step within the offered boundary, excluding the target."""
    candidate_ports = (set(operation.__bilt_parameters__) & boundary) - {output}
    child_inputs = operation.required_inputs_for(output, backend, within=candidate_ports)
    if child_inputs is None:
        return None
    return PlanStep(operation=operation, output=output, child_inputs=child_inputs)


class _TargetSettlement:
    """Request-local dependency traversal; unestablished candidates retain cycle evidence."""

    def __init__(
        self,
        assignments: collections.abc.Mapping[str, BiltModelConstituent],
        available: collections.abc.Set[str],
        backend: Backend,
        *,
        preferred_boundaries: PreferredChildBoundaries = None,
    ) -> None:
        self.assignments = assignments
        self.backend = backend
        self.preferred_boundaries = preferred_boundaries
        self.defer_child_boundary = is_child_boundary_probe()
        self.fixed = frozenset(available)
        self.established = set(available)
        self.candidates = self.established | set(assignments)
        self.steps: dict[str, PlanStep] = {}
        self.requested: set[str] = set()
        self.active: set[str] = set()
        self.stalled_at: dict[str, int] = {}
        self.cycle_visits = 0

    def settle(self, targets: tuple[str, ...]) -> tuple[tuple[PlanStep, ...], frozenset[str]]:
        """Settle targets in order and report the accumulated steps and rejected outputs."""
        for target in targets:
            self._settle_target(target)
        return (
            tuple(self.steps[name] for name in sorted(self.steps)),
            frozenset((self.requested & self.assignments.keys()) - self.steps.keys()),
        )

    def _settle_target(self, output: str) -> None:
        """Revisit stalled dependencies whenever another value was established."""
        while output not in self.established:
            before = len(self.established)
            pending = [self._resolve(output)]
            while pending:
                try:
                    dependency = next(pending[-1])
                except StopIteration:
                    pending.pop()
                else:
                    pending.append(self._resolve(dependency))
            if len(self.established) == before:
                break

    def _resolve(self, attribute: str) -> collections.abc.Iterator[str]:
        if attribute in self.active:
            self.cycle_visits += 1
            return
        revision = len(self.established)
        if attribute in self.established or self.stalled_at.get(attribute) == revision:
            return
        self.requested.add(attribute)
        operation = self.assignments.get(attribute)
        if operation is None:
            return
        self.active.add(attribute)
        cycle_visits = self.cycle_visits
        try:
            if isinstance(operation, SubSystemConstituent):
                step = yield from self._child_step(operation, attribute)
            else:
                step = PlanStep(operation=operation, output=attribute)
            if step is None:
                self.steps.pop(attribute, None)
            else:
                self.steps[attribute] = step
                yield from step.consumed
                if set(step.consumed) <= self.established:
                    self.established.add(attribute)
        finally:
            self.active.remove(attribute)
        # Assignments, supplied inputs and hints are fixed for this settlement.
        # Child route queries here are structural. A realisation failure retries
        # with a fresh settlement and invalidates the request's route cache.
        # If an active ancestor blocked this walk, another stack may resolve it.
        if revision == len(self.established) and cycle_visits == self.cycle_visits:
            self.stalled_at[attribute] = revision

    def _child_step(
        self, operation: SubSystemConstituent, output: str
    ) -> collections.abc.Generator[str, None, PlanStep | None]:
        """Try preferred, established and finally speculative child boundaries."""
        # Preferred directions can depend on a pending parent-local coupled block.
        preferred = None if self.preferred_boundaries is None else self.preferred_boundaries.get(output)
        if preferred is not None and preferred <= self.candidates:
            yield from sorted(preferred)
            step = _lookup_child_step(operation, output, preferred | self.fixed, self.backend)
            if step is not None:
                return step
        ports = sorted((set(operation.__bilt_parameters__) & self.candidates) - {output})
        # Establish parent-produced boundary inputs together before asking the
        # child to search with an unnecessarily incomplete set of supplied ports.
        yield from self._settle_parent_inputs(ports)
        step = self._established_child_step(operation, output)
        if step is not None:
            return step
        # Establish additional child-produced ports, retrying only on progress.
        for port in ports:
            if not isinstance(self.assignments.get(port), SubSystemConstituent):
                continue
            before = len(self.established)
            yield port
            if len(self.established) != before:
                step = _lookup_child_step(operation, output, self.established, self.backend)
                if step is not None:
                    return step
        # The initial probe must defer speculative boundaries to the full search.
        if self.defer_child_boundary and not self.established.issuperset(ports):
            raise DeferredChildBoundaryError
        # Retain cyclic/unresolved candidates for explicit checks without
        # claiming their dependencies have been established.
        return _lookup_child_step(operation, output, self.candidates, self.backend)

    def _settle_parent_inputs(self, ports: list[str]) -> collections.abc.Iterator[str]:
        for port in ports:
            if isinstance(self.assignments.get(port), SubSystemConstituent):
                continue
            yield port
            if self.defer_child_boundary and port not in self.established:
                raise DeferredChildBoundaryError

    def _established_child_step(self, operation: SubSystemConstituent, output: str) -> PlanStep | None:
        """Avoid constraining a child with its own already-computed sibling outputs.

        Prefer the ordinary route. Only if the child's requested route is
        structurally overconstrained do we retry without outputs produced by
        this same child in the parent. Explicitly supplied ports stay fixed.
        """
        step = _lookup_child_step(operation, output, self.established, self.backend)
        if step is None or step.child_inputs is None:
            return step

        sibling_outputs = {
            port
            for port in self.established
            if port not in self.fixed and port != output and self.assignments.get(port) is operation
        }
        if not sibling_outputs or not any(operation.child_port(port) in step.child_inputs for port in sibling_outputs):
            return step

        child_incidence = operation.implementation.structural_analysis().incidence
        try:
            validate_request_structure(
                child_incidence,
                set(step.child_inputs),
                operation.child_port(output),
            )
        except BiltOverconstrainedError:
            reduced = _lookup_child_step(operation, output, self.established - sibling_outputs, self.backend)
            if reduced is not None and reduced.child_inputs is not None:
                try:
                    validate_request_structure(
                        child_incidence,
                        set(reduced.child_inputs),
                        operation.child_port(output),
                    )
                except BiltOverconstrainedError:
                    pass
                else:
                    return reduced
        return step
