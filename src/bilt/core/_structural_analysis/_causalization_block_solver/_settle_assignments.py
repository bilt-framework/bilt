"""Adapt native dependency settlement to model constituents and child routes."""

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

from bilt._native import NativeTargetSettlement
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
_resolution_budget: ContextVar[int | None] = ContextVar("_resolution_budget", default=None)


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


def settle_assignments(
    assignments: collections.abc.Mapping[str, BiltModelConstituent],
    available: collections.abc.Set[str],
    backend: Backend,
    *,
    target: str,
    preferred_boundaries: PreferredChildBoundaries = None,
) -> tuple[tuple[PlanStep, ...], frozenset[str]]:
    """Settle one target using the native request-local dependency state machine."""
    return _settle(assignments, available, backend, (target,), preferred_boundaries)


def settle_assignments_many(
    assignments: collections.abc.Mapping[str, BiltModelConstituent],
    available: collections.abc.Set[str],
    backend: Backend,
    *,
    targets: tuple[str, ...],
) -> tuple[tuple[PlanStep, ...], frozenset[str]]:
    """Settle several targets against one matching and native state machine."""
    return _settle(assignments, available, backend, targets)


def _settle(
    assignments: collections.abc.Mapping[str, BiltModelConstituent],
    available: collections.abc.Set[str],
    backend: Backend,
    targets: tuple[str, ...],
    preferred_boundaries: PreferredChildBoundaries = None,
) -> tuple[tuple[PlanStep, ...], frozenset[str]]:
    ordered_names, ids, operations, rows, preferred = _build_settlement_table(
        assignments,
        available,
        targets,
        preferred_boundaries,
    )
    engine = NativeTargetSettlement(
        rows,
        [ids[name] for name in available],
        [ids[name] for name in targets],
        preferred,
        defer_child_boundary=is_child_boundary_probe(),
        resolution_budget=_resolution_budget.get(),
    )
    while action := engine.next_action():
        kind, output_id, boundary_ids, policy = action
        if kind == "deferred":
            raise DeferredChildBoundaryError
        if kind == "budget_exceeded":
            msg = "Native settlement exceeded its resolution-entry budget."
            raise TypeError(msg)
        operation = assignments[ordered_names[output_id]]
        if not isinstance(operation, SubSystemConstituent):
            msg = f"Native settlement requested a child route for {operation!r}."
            raise TypeError(msg)
        boundary = {ordered_names[index] for index in boundary_ids}
        step = (
            _established_child_step(
                operation,
                ordered_names[output_id],
                boundary,
                backend,
                assignments=assignments,
                available=available,
            )
            if policy == "established"
            else _lookup_child_step(operation, ordered_names[output_id], boundary, backend)
        )
        inputs = (
            None
            if step is None or step.child_inputs is None
            else [ids[operation.qualify(port)] for port in step.child_inputs]
        )
        engine.resume_child_route(inputs)

    settled, rejected = engine.results()
    steps = tuple(
        PlanStep(
            operation=operations[operation_id],
            output=ordered_names[output_id],
            child_inputs=(_child_inputs(operations[operation_id], child_input_ids, ordered_names)),
        )
        for output_id, operation_id, _, child_input_ids in settled
    )
    return steps, frozenset(ordered_names[index] for index in rejected)


def _build_settlement_table(
    assignments: collections.abc.Mapping[str, BiltModelConstituent],
    available: collections.abc.Set[str],
    targets: tuple[str, ...],
    preferred_boundaries: PreferredChildBoundaries,
) -> tuple[
    list[str],
    dict[str, int],
    list[BiltModelConstituent],
    list[tuple[int, list[int], list[int], bool] | None],
    list[tuple[int, list[int]]],
]:
    names = set(available) | set(assignments)
    for output, operation in assignments.items():
        names.update(operation.__bilt_parameters__)
        if not isinstance(operation, SubSystemConstituent):
            names.update(PlanStep(operation=operation, output=output).consumed)
    if preferred_boundaries is not None:
        names.update(preferred_boundaries)
        for boundary in preferred_boundaries.values():
            names.update(boundary)
    names.update(targets)
    ordered_names = sorted(names)
    ids = {name: index for index, name in enumerate(ordered_names)}

    operation_ids: dict[int, int] = {}
    operations: list[BiltModelConstituent] = []
    rows: list[tuple[int, list[int], list[int], bool] | None] = [None] * len(ordered_names)
    for output, operation in assignments.items():
        operation_id = operation_ids.get(id(operation))
        if operation_id is None:
            operation_id = len(operations)
            operation_ids[id(operation)] = operation_id
            operations.append(operation)
        is_child = isinstance(operation, SubSystemConstituent)
        dependencies = [] if is_child else [ids[name] for name in PlanStep(operation=operation, output=output).consumed]
        child_ports = [ids[name] for name in operation.__bilt_parameters__] if is_child else []
        rows[ids[output]] = (operation_id, dependencies, child_ports, is_child)

    preferred = (
        []
        if preferred_boundaries is None
        else [(ids[output], [ids[name] for name in boundary]) for output, boundary in preferred_boundaries.items()]
    )
    return ordered_names, ids, operations, rows, preferred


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


def _established_child_step(  # noqa: PLR0913
    operation: SubSystemConstituent,
    output: str,
    established: collections.abc.Set[str],
    backend: Backend,
    *,
    assignments: collections.abc.Mapping[str, BiltModelConstituent],
    available: collections.abc.Set[str],
) -> PlanStep | None:
    """Retry without derived siblings only when the ordinary child route overconstrains."""
    step = _lookup_child_step(operation, output, established, backend)
    if step is None or step.child_inputs is None:
        return step

    sibling_outputs = {
        port for port in established if port not in available and port != output and assignments.get(port) is operation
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
        reduced = _lookup_child_step(operation, output, established - sibling_outputs, backend)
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


def _child_inputs(
    operation: BiltModelConstituent,
    input_ids: list[int] | None,
    names: list[str],
) -> frozenset[str] | None:
    if input_ids is None:
        return None
    if not isinstance(operation, SubSystemConstituent):
        msg = f"Native settlement returned child inputs for {operation!r}."
        raise TypeError(msg)
    return frozenset(operation.child_port(names[index]) for index in input_ids)
