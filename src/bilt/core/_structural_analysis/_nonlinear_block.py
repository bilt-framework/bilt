"""Recognise the deliberately small scalar nonlinear prototype subset."""

import dataclasses
import typing

from bilt.core._equation import BasicEquation
from bilt.core._errors import BiltAnalysisError
from bilt.core._structural_analysis._linear_domains import declared_linear_domains
from bilt.symbolic._atoms import ADD, INV, MUL, NEG, POW, FloatType, IntType, QuantityType, SymbolType

if typing.TYPE_CHECKING:
    from bilt.core._structural_analysis._plan import PlanBlock
    from bilt.symbolic._tree import Tree


MAX_UNKNOWNS = 8


class BiltNonlinearBlockError(BiltAnalysisError):
    """A coupled block is outside the supported nonlinear subset."""


@dataclasses.dataclass(frozen=True)
class NonlinearBlock:
    unknowns: tuple[str, ...]
    inputs: tuple[str, ...]
    rows: tuple[tuple[Tree, Tree], ...]


def _scalar_arithmetic(tree: Tree) -> bool:
    if tree.is_leaf:
        return tree.head.atom_type in (FloatType, IntType, QuantityType, SymbolType)
    return tree.head in (ADD, INV, MUL, NEG, POW) and all(_scalar_arithmetic(child) for child in tree.args)


def extract_nonlinear_block(block: PlanBlock) -> NonlinearBlock:
    """Retain original equalities, with no numerical probing or symbolic isolation."""
    unknowns = tuple(sorted(block.outputs))
    if not 1 <= len(unknowns) <= MAX_UNKNOWNS or len(unknowns) != len(block.steps):
        message = "Nonlinear prototype requires a small square block."
        raise BiltNonlinearBlockError(message)
    rows = []
    seen: set[int] = set()
    for step in sorted(block.steps, key=lambda step: step.output):
        equation = step.operation
        if not isinstance(equation, BasicEquation) or id(equation) in seen:
            message = "Nonlinear blocks require distinct primitive equations."
            raise BiltNonlinearBlockError(message)
        seen.add(id(equation))
        tree = equation.__bilt_equation_tree__
        if (
            not tree.is_equality
            or step.output not in equation.__bilt_parameters__
            or not _scalar_arithmetic(tree.left)
            or not _scalar_arithmetic(tree.right)
        ):
            message = "Nonlinear prototype supports only scalar arithmetic equalities."
            raise BiltNonlinearBlockError(message)
        if any(declaration.over_a_domain for declaration in equation.__bilt_port_declarations__.values()):
            message = "Nonlinear prototype does not support tensor-only ports."
            raise BiltNonlinearBlockError(message)
        rows.append((tree.left, tree.right))
    if any(domain.axes for domain in declared_linear_domains(block).values()):
        message = "Nonlinear prototype does not support non-scalar domain hints."
        raise BiltNonlinearBlockError(message)
    return NonlinearBlock(unknowns, tuple(sorted(block.inputs)), tuple(rows))
