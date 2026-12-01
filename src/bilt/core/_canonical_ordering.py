import dataclasses
from typing import TYPE_CHECKING

from bilt.symbolic._domains import Axis, Domain

if TYPE_CHECKING:
    from bilt.core._evaluation_context import EvaluationContext


@dataclasses.dataclass(frozen=True)
class CanonicalizedDomain:
    domain: Domain


def canonicalized(domain: Domain, canonical_order: Domain) -> CanonicalizedDomain:
    """Puts axes in canonical order.

    Order determined by the order of axes in the current
    evaluation's domain registry.
    """
    canonicalised_axes: list[Axis] = [axis for axis in canonical_order.axes if axis in domain.axes]

    return CanonicalizedDomain(Domain(tuple(canonicalised_axes)))


def _derive_canonical_order(current_evaluation: EvaluationContext) -> Domain:
    return Domain(tuple(current_evaluation.domains._bindings.keys()))  # noqa: SLF001
