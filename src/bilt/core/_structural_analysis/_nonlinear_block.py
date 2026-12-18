"""Backend-independent scalar residual representation of primitive equations."""

import dataclasses
import typing

from bilt.core._equation import BasicEquation
from bilt.core._structural_analysis._qualified_block import QualifiedBlock, QualifiedEquation
from bilt.symbolic._algebra._expr_ops import subtract
from bilt.symbolic._atoms import ADD, INV, MUL, NEG, POW, FloatType, IntType, QuantityType, SymbolType
from bilt.symbolic._differentiation import jvp_tree
from bilt.symbolic._errors import BiltSymbolicError
from bilt.symbolic._tree import int_tree

if typing.TYPE_CHECKING:
    from bilt.core._structural_analysis._plan import PlanBlock
    from bilt.symbolic._tree import Tree


@dataclasses.dataclass(frozen=True)
class ResidualBlock:
    """Original source rows, stable unknown order and symbolic residuals."""

    rows: tuple[QualifiedEquation, ...]
    unknowns: tuple[str, ...]
    residuals: tuple[Tree, ...]

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(row.label for row in self.rows)

    def jacobian(self) -> tuple[tuple[Tree, ...], ...] | None:
        """Reuse symbolic differentiation, falling back for unsupported expressions."""
        try:
            return tuple(tuple(jvp_tree(row, {name: int_tree(1)}) for name in self.unknowns) for row in self.residuals)
        except BiltSymbolicError:
            return None


def _arithmetic(tree: Tree) -> bool:
    if tree.is_leaf:
        return tree.head.atom_type in (FloatType, IntType, QuantityType, SymbolType)
    return tree.head in (ADD, INV, MUL, NEG, POW) and all(_arithmetic(child) for child in tree.args)


def extract_residual_block(block: PlanBlock | QualifiedBlock) -> ResidualBlock | None:
    """Accept square distinct primitive arithmetic equalities."""
    if isinstance(block, QualifiedBlock):
        rows = block.rows
        unknowns = block.unknowns
    else:
        steps = sorted(block.steps, key=lambda step: step.output)
        local_rows = []
        for step in steps:
            equation = step.operation
            if not isinstance(equation, BasicEquation) or step.output not in equation.__bilt_parameters__:
                return None
            local_rows.append(QualifiedEquation(equation))
        rows = tuple(local_rows)
        unknowns = tuple(step.output for step in steps)
    if len(set(rows)) != len(rows) or len(set(unknowns)) != len(rows) or len(unknowns) != len(rows):
        return None
    if any(not row.tree.is_equality or not all(_arithmetic(side) for side in row.tree.args) for row in rows):
        return None
    return ResidualBlock(rows, unknowns, tuple(subtract(*row.tree.args) for row in rows))
