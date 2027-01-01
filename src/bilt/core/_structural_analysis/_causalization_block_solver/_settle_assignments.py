"""Adapt native dependency settlement to model constituents and child routes."""

__all__ = [
    "DeferredChildBoundaryError",
    "PreferredChildBoundaries",
    "child_boundary_probe",
    "is_child_boundary_probe",
    "settled_blocks",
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
    from bilt._native import NativeLocalMatching, NativePlanningSession, _LocalPlanProgress
    from bilt.core._model_constituent import BiltModelConstituent
    from bilt.core._structural_analysis._causalization_block_solver._matching import LocalCandidate


type PreferredChildBoundaries = collections.abc.Mapping[str, frozenset[str]] | None
type PlannedBlocks = tuple[tuple[tuple[PlanStep, ...], bool], ...]

_child_boundary_probe: ContextVar[bool] = ContextVar("_child_boundary_probe", default=False)
_resolution_budget: ContextVar[int | None] = ContextVar("_resolution_budget", default=None)


def is_child_boundary_probe() -> bool:
    """Whether the first matching is testing established child routes only."""
    return _child_boundary_probe.get()


def settlement_route_policy() -> tuple[bool, int | None]:
    """Return the traversal controls that can change the outcome of a route query."""
    return is_child_boundary_probe(), _resolution_budget.get()


@contextmanager
def child_boundary_probe() -> collections.abc.Generator[None]:
    """Defer speculative child search until preference hints have been tried."""
    token = _child_boundary_probe.set(True)
    try:
        yield
    finally:
        _child_boundary_probe.reset(token)


@contextmanager
def native_resolution_budget(limit: int | None) -> collections.abc.Generator[None]:
    """Apply a native traversal budget to the current structural-search context."""
    token = _resolution_budget.set(limit)
    try:
        yield
    finally:
        _resolution_budget.reset(token)


class DeferredChildBoundaryError(Exception):
    """The initial matching needs to consider a child input that is not established."""


def settled_blocks(  # noqa: PLR0913
    assignments: LocalCandidate,
    available: collections.abc.Set[str],
    backend: Backend,
    *,
    targets: tuple[str, ...],
    preferred_boundaries: PreferredChildBoundaries = None,
    inputs_only: bool = False,
) -> tuple[PlannedBlocks | str, list[int]]:
    """Run settlement and order its dependency blocks before decoding the steps."""
    incidence = assignments.incidence
    names = incidence.planning_names
    ids = incidence.planning_ids
    operation_at = incidence.constituent
    engine = assignments.session
    action, blocks, missing, required = start_local_plan(
        engine,
        assignments.matching,
        [ids[name] for name in targets if name in ids],
        _indexed_boundaries(ids, preferred_boundaries),
        settlement_route_policy(),
        inputs_only=inputs_only,
    )
    while action is not None:
        inputs = _resolve_route_action(action, assignments, available, backend, ordered_names=names, ids=ids)
        action, blocks, missing, required = resume_local_plan(engine, inputs, inputs_only=inputs_only)
    if missing is not None:
        return names[missing], required
    if not blocks:
        return (), required
    decoded = tuple(
        (
            tuple(
                _plan_step(output, operation, child_inputs, names, operation_at)
                for output, operation, child_inputs in steps
            ),
            cyclic,
        )
        for steps, cyclic in blocks
    )
    return decoded, required


def _indexed_boundaries(
    ids: collections.abc.Mapping[str, int], boundaries: PreferredChildBoundaries
) -> list[tuple[int, list[int]]]:
    # A proposed boundary containing a port outside the topology is ineligible.
    return [
        (ids[output], [ids[name] for name in boundary])
        for output, boundary in (boundaries or {}).items()
        if output in ids and boundary <= ids.keys()
    ]


def start_local_plan(  # noqa: PLR0913
    session: NativePlanningSession,
    matching: NativeLocalMatching,
    targets: list[int],
    boundaries: list[tuple[int, list[int]]],
    options: tuple[bool, int | None],
    *,
    inputs_only: bool,
) -> _LocalPlanProgress:
    return session.start_plan(matching, targets, boundaries, options, inputs_only)


def resume_local_plan(
    session: NativePlanningSession, inputs: list[int] | None, *, inputs_only: bool
) -> _LocalPlanProgress:
    return session.resume_plan(inputs, inputs_only)


def _resolve_route_action(  # noqa: PLR0913 - Python route policy and source sidecar
    action: tuple[str, int, list[int], str],
    assignments: collections.abc.Mapping[str, BiltModelConstituent],
    available: collections.abc.Set[str],
    backend: Backend,
    *,
    ordered_names: collections.abc.Sequence[str],
    ids: collections.abc.Mapping[str, int],
) -> list[int] | None:
    kind, output_id, boundary_ids, policy = action
    if kind == "deferred":
        raise DeferredChildBoundaryError
    if kind == "budget_exceeded":
        msg = "Native settlement exceeded its resolution-entry budget."
        raise TypeError(msg)
    output = ordered_names[output_id]
    operation = assignments[output]
    if not isinstance(operation, SubSystemConstituent):
        msg = f"Native settlement requested a child route for {operation!r}."
        raise TypeError(msg)
    boundary = {ordered_names[index] for index in boundary_ids}
    child_inputs = (
        _established_child_inputs(operation, output, boundary, backend, assignments=assignments, available=available)
        if policy == "established"
        else _lookup_child_inputs(operation, output, boundary, backend)
    )
    if child_inputs is None:
        return None
    return [ids[operation.qualify(port)] for port in child_inputs]


def _plan_step(
    output: int,
    operation: int,
    inputs: list[int] | None,
    names: collections.abc.Sequence[str],
    operation_at: collections.abc.Callable[[int], BiltModelConstituent],
) -> PlanStep:
    source = operation_at(operation)
    return PlanStep(
        operation=source,
        output=names[output],
        child_inputs=_child_inputs(source, inputs, names),
    )


def _lookup_child_inputs(
    operation: SubSystemConstituent,
    output: str,
    boundary: collections.abc.Set[str],
    backend: Backend,
) -> frozenset[str] | None:
    """Find child inputs within the offered boundary, excluding the target."""
    candidate_ports = (set(operation.__bilt_parameters__) & boundary) - {output}
    return operation.required_inputs_for(output, backend, within=candidate_ports)


def _established_child_inputs(  # noqa: PLR0913
    operation: SubSystemConstituent,
    output: str,
    established: collections.abc.Set[str],
    backend: Backend,
    *,
    assignments: collections.abc.Mapping[str, BiltModelConstituent],
    available: collections.abc.Set[str],
) -> frozenset[str] | None:
    """Retry without derived siblings only when the ordinary child route overconstrains."""
    child_inputs = _lookup_child_inputs(operation, output, established, backend)
    if child_inputs is None:
        return child_inputs

    sibling_outputs = {
        port for port in established if port not in available and port != output and assignments.get(port) is operation
    }
    if not sibling_outputs or not any(operation.child_port(port) in child_inputs for port in sibling_outputs):
        return child_inputs

    child_incidence = operation.implementation.structural_analysis().incidence
    try:
        validate_request_structure(
            child_incidence,
            set(child_inputs),
            operation.child_port(output),
        )
    except BiltOverconstrainedError:
        reduced = _lookup_child_inputs(operation, output, established - sibling_outputs, backend)
        if reduced is not None:
            try:
                validate_request_structure(
                    child_incidence,
                    set(reduced),
                    operation.child_port(output),
                )
            except BiltOverconstrainedError:
                pass
            else:
                return reduced
    return child_inputs


def _child_inputs(
    operation: BiltModelConstituent,
    input_ids: list[int] | None,
    names: collections.abc.Sequence[str],
) -> frozenset[str] | None:
    if input_ids is None:
        return None
    if not isinstance(operation, SubSystemConstituent):
        msg = f"Native settlement returned child inputs for {operation!r}."
        raise TypeError(msg)
    return frozenset(operation.child_port(names[index]) for index in input_ids)
