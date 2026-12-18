"""Scalar arithmetic residual formulation, independent of numerical guesses."""

import dataclasses
import typing

from bilt.core._equation import BasicEquation
from bilt.symbolic._algebra._expr_ops import subtract
from bilt.symbolic._atoms import ADD, INV, MUL, NEG, POW, FloatType, IntType, QuantityType, SymbolType

if typing.TYPE_CHECKING:
    from bilt.core._structural_analysis._plan import PlanBlock
    from bilt.symbolic._tree import Tree


@dataclasses.dataclass(frozen=True)
class ResidualBlock:
    """Original local source equalities and symbolic residuals."""

    block: PlanBlock
    unknowns: tuple[str, ...]
    equations: tuple[BasicEquation, ...]
    residuals: tuple[Tree, ...]

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(equation.__bilt_name__ for equation in self.equations)


def _arithmetic(tree: Tree) -> bool:
    if tree.is_leaf:
        return tree.head.atom_type in (FloatType, IntType, QuantityType, SymbolType)
    return tree.head in (ADD, INV, MUL, NEG, POW) and all(_arithmetic(child) for child in tree.args)


def extract_residual_block(block: PlanBlock) -> ResidualBlock | None:
    """Recognise square, local primitive arithmetic blocks, without solving them."""
    steps = sorted(block.steps, key=lambda step: step.output)
    unknowns = tuple(step.output for step in steps)
    if len(set(unknowns)) != len(steps) or any(not name.isidentifier() for name in block.inputs | block.outputs):
        return None
    equations = []
    for step in steps:
        equation = step.operation
        if not isinstance(equation, BasicEquation) or step.output not in equation.__bilt_parameters__:
            return None
        tree = equation.__bilt_equation_tree__
        if not tree.is_equality or not all(_arithmetic(side) for side in tree.args):
            return None
        equations.append(equation)
    if len(set(equations)) != len(steps):
        return None
    return ResidualBlock(
        block,
        unknowns,
        tuple(equations),
        tuple(subtract(*equation.__bilt_equation_tree__.args) for equation in equations),
    )
