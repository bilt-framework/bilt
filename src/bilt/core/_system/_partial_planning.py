"""Bridge explicit partial inputs to the bounded coordinate structural planner."""

import dataclasses
import itertools
import typing

from bilt.core._equation import BasicEquation
from bilt.core._errors import BiltAnalysisError
from bilt.core._structural_analysis._compact_incidence import UnknownCoordinate, build_compact_incidence
from bilt.core._structural_analysis._coordinate_planning import plan_coordinates
from bilt.core._structural_analysis._linear_domains import equation_domain_hints, merge_domain_hints
from bilt.core._tensors._partial_tensor import PartialTensor
from bilt.core._tensors._tensors import _TensorBase
from bilt.symbolic._domains import Domain

if typing.TYPE_CHECKING:
    from bilt.core._domain_registry import DomainRegistry
    from bilt.core._model_constituent import BiltModelConstituent
    from bilt.core._structural_analysis._coordinate_planning import CoordinatePlan
    from bilt.symbolic._axes import Axis, Coordinate


@dataclasses.dataclass(frozen=True, slots=True)
class PartialPlanKey:
    output: str
    known_domains: frozenset[tuple[str, Domain]]
    unknown_domains: frozenset[tuple[str, Domain]]
    extents: frozenset[tuple[Axis, int]]
    coordinates: tuple[tuple[Axis, tuple[Coordinate, ...]], ...]
    prescribed: frozenset[UnknownCoordinate]


def _unknown_domains(
    equations: tuple[BasicEquation, ...],
    partials: dict[str, PartialTensor],
    known: dict[str, Domain],
) -> dict[str, Domain]:
    unknown = {name: value.domain for name, value in partials.items()}
    hints = merge_domain_hints(hint for equation in equations for hint in equation_domain_hints(equation))
    for equation in equations:
        for name, declaration in equation.__bilt_port_declarations__.items():
            if declaration.required_domain is not None:
                hints = merge_domain_hints((*hints.items(), (name, declaration.required_domain)))
    for name in {name for equation in equations for name in equation.__bilt_parameters__} - known.keys():
        if name in unknown:
            if name in hints and set(hints[name].axes) != set(unknown[name].axes):
                msg = f"Partial tensor domain conflicts with equation hint for {name!r}."
                raise BiltAnalysisError(msg)
        elif name in hints:
            unknown[name] = hints[name]
        else:
            msg = f"Coordinate planning requires an explicit Domain hint for {name!r}."
            raise BiltAnalysisError(msg)
    return unknown


def plan_partial_inputs(
    components: tuple[BiltModelConstituent, ...],
    inputs: dict[str, object],
    output: str,
    bindings: DomainRegistry,
    cache: dict[PartialPlanKey, CoordinatePlan],
) -> tuple[PartialPlanKey, CoordinatePlan]:
    """Use explicit layouts; do not infer domains by expanding all possible shapes."""
    partials = {name: value for name, value in inputs.items() if isinstance(value, PartialTensor)}
    if not partials:
        msg = "Coordinate planning requires at least one partial tensor."
        raise BiltAnalysisError(msg)
    prescribed = frozenset(
        UnknownCoordinate(name, (index,))
        for name, value in partials.items()
        for index, _ in value.resolve(bindings.axis(value.axis))
    )
    equations = tuple(component for component in components if isinstance(component, BasicEquation))
    if len(equations) != len(components) or any(
        equation.__bilt_sub_systems__ or not equation.__bilt_equation_tree__.is_equality for equation in equations
    ):
        msg = "Coordinate planning supports only flat equality systems."
        raise BiltAnalysisError(msg)
    known = {
        name: value.domain if isinstance(value, _TensorBase) else Domain.scalar()
        for name, value in inputs.items()
        if name not in partials
    }
    unknown = _unknown_domains(equations, partials, known)
    if output not in unknown:
        msg = f"Requested coordinate port {output!r} is not an unknown."
        raise BiltAnalysisError(msg)
    extents = frozenset(
        (axis, bindings.size(axis)) for domain in (*known.values(), *unknown.values()) for axis in domain.axes
    )
    key = PartialPlanKey(
        output,
        frozenset(known.items()),
        frozenset(unknown.items()),
        extents,
        bindings.coordinate_signature(),
        prescribed,
    )
    if key not in cache:
        incidence = build_compact_incidence(
            tuple(equation.__bilt_equation_tree__ for equation in equations), unknown, known
        )
        targets = frozenset(
            UnknownCoordinate(output, indices)
            for indices in itertools.product(*(range(bindings.size(axis)) for axis in unknown[output].axes))
        )
        cache[key] = plan_coordinates(incidence, bindings, targets, known_coordinates=prescribed)
    return key, cache[key]
