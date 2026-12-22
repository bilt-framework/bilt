"""Recognise unavoidable coupling before enumerating execution candidates."""

__all__ = ["unavoidable_coupled_outputs"]

import typing

from bilt._native import coupled_components
from bilt.core._equation import BasicEquation
from bilt.core._structural_analysis._block_classification import classify_coupled_block
from bilt.core._structural_analysis._linear_block import BiltLinearBlockError
from bilt.core._structural_analysis._plan import PlanBlock, PlanStep
from bilt.core._structural_analysis._qualified_block import QualifiedBlock, QualifiedEquation
from bilt.core._transform import BasicTransform

if typing.TYPE_CHECKING:
    from bilt.core._structural_analysis._causalization_block_solver._expand_structure import (
        ExpandedConstraint,
        ExpansionSnapshot,
    )


def unavoidable_coupled_outputs(
    structure: ExpansionSnapshot,
    output: str,
    *,
    allow_local_linear: bool = False,
    allow_cross_boundary_linear: bool = False,
    allow_local_nonlinear: bool = False,
) -> frozenset[str]:
    """Return coupled ancestors of the target in a complete square region.

    Call after full-scope validation, using its well-determined region when the
    full structure is rectangular. With a perfect assignment of every
    primitive row and unknown, the irreducible equation blocks are invariant
    under alternative perfect matchings. Transforms are forced to their declared
    outputs. Their inputs remain dependencies, never alternative assignments.

    Incomplete, non-square, non-closed or directionally unmatchable regions are
    left to execution search. A cycle in an arbitrary partial assignment is not proof.

    With ``allow_local_linear``, omit components whose primitive equations all
    belong to one implementation and can be extracted in its local namespace.
    A child plans and realises its own blocks. ``allow_cross_boundary_linear``
    also permits supported linear tensor blocks spanning implementation paths; their
    input domains and backend capabilities remain realisation-time checks.
    """
    unknowns = structure.attributes - structure.available
    if not structure.complete or output not in unknowns or len(unknowns) != len(structure.constraints):
        return frozenset()

    if any(constraint.attributes - structure.available - unknowns for constraint in structure.constraints):
        return frozenset()

    names = sorted(unknowns)
    attributes = {name: index for index, name in enumerate(names)}
    rows: list[tuple[list[int], int | None]] = []
    for constraint in structure.constraints:
        direction = None
        if isinstance(constraint.operation, BasicTransform):
            declared = ".".join((*constraint.path, constraint.operation.__bilt_name__))
            if declared not in attributes:
                return frozenset()
            direction = attributes[declared]
        rows.append((sorted(attributes[name] for name in constraint.attributes & unknowns), direction))

    unsupported: set[str] = set()
    for component in coupled_components(rows, attributes[output]):
        outputs = [names[attribute] for attribute, _ in component]
        assigned = {names[attribute]: structure.constraints[row] for attribute, row in component}
        if allow_local_linear and _locally_supported(outputs, assigned, allow_nonlinear=allow_local_nonlinear):
            continue
        if allow_cross_boundary_linear and _qualified_supported(
            outputs, assigned, allow_nonlinear=allow_local_nonlinear
        ):
            continue
        unsupported.update(outputs)
    return frozenset(unsupported)


def _locally_supported(
    outputs: list[str], assigned: dict[str, ExpandedConstraint], *, allow_nonlinear: bool = False
) -> bool:
    """Check a single owner's equations using child-local output names."""
    path = assigned[outputs[0]].path
    if any(assigned[name].path != path for name in outputs):
        return False
    prefix = ".".join((*path, "")) if path else ""
    if any(not name.startswith(prefix) for name in outputs):
        return False
    block = PlanBlock(
        steps=tuple(PlanStep(operation=assigned[name].operation, output=name[len(prefix) :]) for name in outputs),
        is_cyclic=True,
    )
    try:
        classify_coupled_block(block, allow_nonlinear=allow_nonlinear and not path)
    except BiltLinearBlockError:
        return False
    return True


def _qualified_supported(
    outputs: list[str], assigned: dict[str, ExpandedConstraint], *, allow_nonlinear: bool = False
) -> bool:
    if not all(isinstance(assigned[name].operation, BasicEquation) for name in outputs):
        return False
    try:
        block = QualifiedBlock(
            tuple(
                QualifiedEquation(typing.cast("BasicEquation", assigned[name].operation), assigned[name].path)
                for name in outputs
            ),
            tuple(outputs),
        )
        classify_coupled_block(block, allow_nonlinear=allow_nonlinear)
    except BiltLinearBlockError:
        return False
    return True
