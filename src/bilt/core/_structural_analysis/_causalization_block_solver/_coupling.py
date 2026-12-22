"""Recognise unavoidable coupling before enumerating execution candidates."""

import typing

from bilt.core._equation import BasicEquation
from bilt.core._structural_analysis._block_classification import classify_coupled_block
from bilt.core._structural_analysis._linear_block import BiltLinearBlockError
from bilt.core._structural_analysis._plan import PlanBlock, PlanStep
from bilt.core._structural_analysis._qualified_block import QualifiedBlock, QualifiedEquation

if typing.TYPE_CHECKING:
    from bilt.core._structural_analysis._causalization_block_solver._expand_structure import ExpandedConstraint
    from bilt.core._structural_analysis._causalization_block_solver._structural_validation import ValidatedStructure

type CoupledAssignment = dict[str, ExpandedConstraint]


def coupled_ancestors(structure: ValidatedStructure, output: str) -> tuple[CoupledAssignment, ...]:
    """Decode the native proof using the original qualified source rows."""
    blocks = structure.incidence.coupled_ancestors(output)
    if not blocks:
        return ()
    offsets = sorted({row for block in blocks for _, row in block})
    constraints = dict(zip(offsets, structure.expansion.constraints(offsets), strict=True))
    return tuple({name: constraints[row] for name, row in block} for block in blocks)


def locally_unsupported_blocks(
    structure: ValidatedStructure, output: str, *, allow_nonlinear: bool = False
) -> tuple[CoupledAssignment, ...]:
    """Keep the proven coupled blocks that cannot be planned within one owner."""
    return tuple(
        block
        for block in coupled_ancestors(structure, output)
        if not _locally_supported(block, allow_nonlinear=allow_nonlinear)
    )


def _locally_supported(assigned: CoupledAssignment, *, allow_nonlinear: bool = False) -> bool:
    """Check a single owner's equations using child-local output names."""
    path = next(iter(assigned.values())).path
    if any(row.path != path for row in assigned.values()):
        return False
    prefix = ".".join((*path, "")) if path else ""
    if any(not name.startswith(prefix) for name in assigned):
        return False
    block = PlanBlock(
        steps=tuple(PlanStep(operation=row.operation, output=name[len(prefix) :]) for name, row in assigned.items()),
        is_cyclic=True,
    )
    try:
        classify_coupled_block(block, allow_nonlinear=allow_nonlinear and not path)
    except BiltLinearBlockError:
        return False
    return True


def supports_qualified_block(assigned: CoupledAssignment, *, allow_nonlinear: bool = False) -> bool:
    """Check a block across implementation paths before backend realisation."""
    if not all(isinstance(row.operation, BasicEquation) for row in assigned.values()):
        return False
    try:
        block = QualifiedBlock(
            tuple(
                QualifiedEquation(typing.cast("BasicEquation", row.operation), row.path) for row in assigned.values()
            ),
            tuple(assigned),
        )
        classify_coupled_block(block, allow_nonlinear=allow_nonlinear)
    except BiltLinearBlockError:
        return False
    return True
