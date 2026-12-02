"""Extract exact linear tensor operators without probing model code or numerical values."""

import dataclasses
import typing

from bilt.core._equation import BasicEquation
from bilt.core._structural_analysis._linear_block import (
    BiltLinearBlockError,
    LinearBlock,
    extract_linear_block,
    extract_qualified_linear_block,
)
from bilt.symbolic._algebra._affine import AffineAnalysisError
from bilt.symbolic._algebra._expr_ops import BINARY_ARG_COUNT, add, multiply, zero
from bilt.symbolic._atoms import ADD, ISEL, MEAN, MUL, NEG, SEL, SUM, CoordinateType, IntType, NamedAxisType, SymbolType
from bilt.symbolic._domains import Domain
from bilt.symbolic._tree import Tree, symbol_tree

if typing.TYPE_CHECKING:
    from bilt.core._structural_analysis._plan import PlanBlock
    from bilt.core._structural_analysis._qualified_block import QualifiedBlock
    from bilt.symbolic._axes import Axis


@dataclasses.dataclass(frozen=True)
class LinearOperatorBlock:
    """Original linear equalities whose operators can couple tensor coordinates.

    Keep each complete receiver so broadcasting precedes reductions and selections.
    """

    block: PlanBlock | QualifiedBlock
    unknowns: tuple[str, ...]
    equations: tuple[tuple[Tree, Tree], ...]

    @property
    def inputs(self) -> frozenset[str]:
        return self.block.inputs


@dataclasses.dataclass(frozen=True)
class MatrixContraction:
    """A single named-axis matrix-vector contraction, before numerical lowering."""

    coefficient: str
    result: str
    axis: Axis

    def infer_domain(self, known: dict[str, Domain]) -> Domain:
        """Use the contracted axis for a shared vector; do not guess batch axes."""
        coefficients = known[self.coefficient]
        result = known[self.result]
        retained = set(coefficients.axes) - {self.axis}
        if (
            len(coefficients.axes) != BINARY_ARG_COUNT
            or self.axis not in coefficients.axes
            or retained != set(result.axes)
        ):
            message = "Cannot infer a matrix-vector contraction domain. Add a Domain hint for the unknown."
            raise BiltLinearBlockError(message)
        return Domain((self.axis,))


def match_matrix_contraction(linear: LinearOperatorBlock) -> MatrixContraction | None:
    """Recognize result == (coefficient * unknown).sum(axis), in either order.

    This deliberately excludes offsets, composed factors, and other reductions.
    Explicit hints still enable the general supported linear operator path.
    """
    if len(linear.unknowns) != 1 or len(linear.equations) != 1:
        return None
    left, right = linear.equations[0]
    if left.head is SUM:
        left, right = right, left
    if left.head.atom_type is not SymbolType or not left.is_leaf or right.head is not SUM:
        return None
    receiver, axis = right.args
    if receiver.head is not MUL or len(receiver.args) != BINARY_ARG_COUNT:
        return None
    unknown = symbol_tree(linear.unknowns[0])
    if unknown not in receiver.args or left == unknown or axis.head.atom_type is not NamedAxisType:
        return None
    first, second = receiver.args
    coefficient = second if first == unknown else first
    if not coefficient.is_leaf or coefficient.head.atom_type is not SymbolType or coefficient == unknown:
        return None
    return MatrixContraction(
        typing.cast("str", coefficient.head.value),
        typing.cast("str", left.head.value),
        typing.cast("Axis", axis.head.value),
    )


def extract_supported_linear_block(block: PlanBlock) -> LinearBlock | LinearOperatorBlock:
    """Prefer pointwise coefficients; retain supported linear tensor operations."""
    try:
        return extract_linear_block(block)
    except BiltLinearBlockError as error:
        if not isinstance(error.__cause__, AffineAnalysisError):
            raise
    steps = tuple(sorted(block.steps, key=lambda step: step.output))
    unknowns = tuple(step.output for step in steps)
    equations = []
    seen = set()
    for step in steps:
        equation = step.operation
        if not isinstance(equation, BasicEquation) or id(equation) in seen:
            message = "Linear operator blocks require distinct primitive equations."
            raise BiltLinearBlockError(message)
        seen.add(id(equation))
        tree = equation.__bilt_equation_tree__
        if (
            not tree.is_equality
            or len(tree.args) != BINARY_ARG_COUNT
            or step.output not in equation.__bilt_parameters__
        ):
            message = "Linear operator blocks require binary equalities and declared outputs."
            raise BiltLinearBlockError(message)
        try:
            _validate_linear(tree.left, frozenset(unknowns))
            _validate_linear(tree.right, frozenset(unknowns))
        except AffineAnalysisError as error:
            message = f"Cannot extract supported linear tensor operators for {equation.__bilt_name__!r}."
            raise BiltLinearBlockError(message) from error
        equations.append((tree.left, tree.right))
    return LinearOperatorBlock(block, unknowns, tuple(equations))


def extract_supported_qualified_block(block: QualifiedBlock) -> LinearBlock | LinearOperatorBlock:
    """Retain qualified receiver expressions for the existing supported tensor operators."""
    try:
        return extract_qualified_linear_block(block)
    except BiltLinearBlockError as error:
        if not isinstance(error.__cause__, AffineAnalysisError):
            raise
    equations = []
    for row in block.rows:
        tree = row.tree
        if not tree.is_equality or len(tree.args) != BINARY_ARG_COUNT:
            message = f"Qualified linear operator row {row.label!r} is not a binary equality."
            raise BiltLinearBlockError(message)
        try:
            _validate_linear(tree.left, frozenset(block.unknowns))
            _validate_linear(tree.right, frozenset(block.unknowns))
        except AffineAnalysisError as error:
            message = f"Cannot extract supported linear tensor operators for {row.label!r}."
            raise BiltLinearBlockError(message) from error
        equations.append((tree.left, tree.right))
    return LinearOperatorBlock(block, block.unknowns, tuple(equations))


def _depends(tree: Tree, symbols: frozenset[str]) -> bool:
    return (tree.is_leaf and tree.head.atom_type is SymbolType and tree.head.value in symbols) or any(
        _depends(child, symbols) for child in tree.args
    )


def _validate_linear(tree: Tree, symbols: frozenset[str]) -> None:
    if not _depends(tree, symbols) or tree.is_leaf:
        return
    if tree.head in (ADD, NEG):
        for child in tree.args:
            _validate_linear(child, symbols)
        return
    if tree.head is MUL:
        dependent = [child for child in tree.args if _depends(child, symbols)]
        if len(dependent) == 1:
            _validate_linear(dependent[0], symbols)
            return
    if tree.head in (SUM, MEAN, ISEL, SEL) and not any(_depends(child, symbols) for child in tree.args[1:]):
        _validate_selection(tree)
        _validate_linear(tree.args[0], symbols)
        return
    message = f"Unsupported unknown-dependent linear operator: {tree!s}."
    raise AffineAnalysisError(message)


def _validate_selection(tree: Tree) -> None:
    if tree.head not in (ISEL, SEL):
        return
    selector = tree.args[-1]
    selector_type = IntType if tree.head is ISEL else CoordinateType
    if not selector.is_leaf or selector.head.atom_type is not selector_type:
        message = "Linear unknown selections require a literal position or coordinate."
        raise AffineAnalysisError(message)


def linear_operator_rows(linear: LinearBlock) -> tuple[Tree, ...]:
    """Reconstruct pointwise linear actions for a joint layout with explicit hints."""
    rows = []
    for row in linear.coefficients:
        tree = zero()
        for coefficient, name in zip(row, linear.unknowns, strict=True):
            tree = add(tree, multiply(coefficient, symbol_tree(name)))
        rows.append(tree)
    return tuple(rows)
