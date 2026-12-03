import contextlib
import functools

from bilt.core._canonical_ordering import _derive_canonical_order
from bilt.core._errors import BiltNoActiveEvaluationError

__all__ = [
    "EvaluationContext",
    "current_evaluation",
]

import typing

from bilt.core._domain_registry import DomainRegistry

if typing.TYPE_CHECKING:
    from collections.abc import Generator

    from bilt.symbolic._domains import Domain

_evaluation_stack: list[EvaluationContext] = []


@typing.final
class EvaluationContext:
    """State shared across one Bilt evaluation."""

    def __init__(self) -> None:
        self.domains = DomainRegistry()

    @functools.cached_property
    def canonical_order(self) -> Domain:
        self.domains.lock_against_new_axes()
        return _derive_canonical_order(self)

    @contextlib.contextmanager
    def candidate_scope(self) -> Generator[EvaluationContext]:
        """Temporarily lower a candidate against a private copy of the bindings."""
        candidate = EvaluationContext()
        candidate.domains = self.domains.fork_for_planning()
        _evaluation_stack.append(candidate)
        try:
            yield candidate
        finally:
            _evaluation_stack.pop()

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
