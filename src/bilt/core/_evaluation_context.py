import contextlib
import functools

from bilt.core._canonical_ordering import _derive_canonical_order
from bilt.core._errors import BiltDomainBindingError, BiltNoActiveEvaluationError

__all__ = [
    "EvaluationContext",
    "current_evaluation",
]

import typing

from bilt.core._domain_registry import DomainRegistry

if typing.TYPE_CHECKING:
    from collections.abc import Generator

    from bilt.symbolic._axes import Axis
    from bilt.symbolic._domains import Domain

_evaluation_stack: list[EvaluationContext] = []


@typing.final
class EvaluationContext:
    """State shared across one Bilt evaluation."""

    def __init__(self) -> None:
        self.domains = DomainRegistry()
        self.planning_path: tuple[str, ...] = ()
        self.discover_generated_axes = False

    @functools.cached_property
    def canonical_order(self) -> Domain:
        self.domains.lock_against_new_axes()
        return _derive_canonical_order(self)

    @contextlib.contextmanager
    def planning_scope(self, name: str) -> Generator[None]:
        """Qualify planning by the logical implementation or child instance."""
        previous = self.planning_path
        self.planning_path = (*previous, name)
        try:
            yield
        finally:
            self.planning_path = previous

    @contextlib.contextmanager
    def candidate_scope(self) -> Generator[EvaluationContext]:
        """Temporarily lower a candidate against a private copy of the bindings."""
        candidate = EvaluationContext()
        candidate.domains = self.domains.fork_for_planning()
        candidate.planning_path = self.planning_path
        candidate.discover_generated_axes = self.discover_generated_axes
        _evaluation_stack.append(candidate)
        try:
            yield candidate
        finally:
            _evaluation_stack.pop()

    @contextlib.contextmanager
    def generated_execution_scope(self, axes: tuple[Axis, ...]) -> Generator[EvaluationContext]:
        """Replay a plan's axis identities in a fresh runtime binding scope."""
        if set(axes).intersection(self.canonical_order.axes):
            message = "Generated axes collide with axes already present in the evaluation."
            raise BiltDomainBindingError(message)
        with self.candidate_scope() as execution:
            for named_axis in axes:
                execution.domains.reserve_axis(named_axis)
            yield execution

    def __enter__(self) -> typing.Self:
        evaluation = _evaluation_stack[-1] if _evaluation_stack else self
        _evaluation_stack.append(evaluation)
        return typing.cast("typing.Self", evaluation)

    def __exit__(self, *_: object) -> None:
        _evaluation_stack.pop()


def current_evaluation() -> EvaluationContext:
    """Return the currently active evaluation."""
    if not _evaluation_stack:
        message = "No Bilt evaluation is currently active."
        raise BiltNoActiveEvaluationError(message)

    return _evaluation_stack[-1]
