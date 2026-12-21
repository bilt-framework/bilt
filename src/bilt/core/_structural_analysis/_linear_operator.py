"""Extract exact linear tensor operators without probing model code or numerical values."""

import dataclasses
import typing

from bilt.core._equation import BasicEquation
from bilt.core._structural_analysis._compiler_session import block_compiler_scope
from bilt.core._structural_analysis._linear_block import (
    BiltLinearBlockError,
    LinearBlock,
    extract_linear_block,
    extract_qualified_linear_block,
)
from bilt.symbolic._algebra._affine import AffineAnalysisError
from bilt.symbolic._algebra._expr_ops import BINARY_ARG_COUNT, add, multiply, zero
from bilt.symbolic._tree import Tree, symbol_tree

if typing.TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from bilt.core._structural_analysis._plan import PlanBlock, PlanStep
    from bilt.core._structural_analysis._qualified_block import QualifiedBlock
    from bilt.symbolic._native_ir import OperatorFailure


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


def extract_supported_linear_block(block: PlanBlock) -> LinearBlock | LinearOperatorBlock:
    """Prefer pointwise coefficients; retain supported linear tensor operations."""
    try:
        return extract_linear_block(block)
    except BiltLinearBlockError as error:
        if not isinstance(error.__cause__, AffineAnalysisError):
            raise
    steps = tuple(sorted(block.steps, key=lambda step: step.output))
    unknowns = tuple(step.output for step in steps)
    return _extract_operator_block(block, unknowns, _local_rows(steps))


def _local_rows(steps: tuple[PlanStep, ...]) -> Iterator[tuple[Tree, str]]:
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
        yield tree, equation.__bilt_name__


def extract_supported_qualified_block(block: QualifiedBlock) -> LinearBlock | LinearOperatorBlock:
    """Retain qualified receiver expressions for the supported tensor operators."""
    try:
        return extract_qualified_linear_block(block)
    except BiltLinearBlockError as error:
        if not isinstance(error.__cause__, AffineAnalysisError):
            raise
    return _extract_operator_block(block, block.unknowns, _qualified_rows(block))


def _qualified_rows(block: QualifiedBlock) -> Iterator[tuple[Tree, str]]:
    for row in block.rows:
        tree = row.tree
        if not tree.is_equality or len(tree.args) != BINARY_ARG_COUNT:
            message = f"Qualified linear operator row {row.label!r} is not a binary equality."
            raise BiltLinearBlockError(message)
        yield tree, row.label


def _extract_operator_block(
    block: PlanBlock | QualifiedBlock, unknowns: tuple[str, ...], rows: Iterable[tuple[Tree, str]]
) -> LinearOperatorBlock:
    # Batch the validated prefix. If a later source row is malformed,
    # a rejection of an earlier mathematical row still takes precedence.
    validated: list[tuple[Tree, str]] = []
    try:
        validated.extend(rows)
    except BiltLinearBlockError:
        _validate_operator_rows(validated, unknowns)
        raise
    _validate_operator_rows(validated, unknowns)
    return LinearOperatorBlock(block, unknowns, tuple((tree.left, tree.right) for tree, _ in validated))


def _validate_operator_rows(rows: list[tuple[Tree, str]], unknowns: tuple[str, ...]) -> None:
    if not rows:
        return
    with block_compiler_scope() as compiler:
        errors = compiler.operator_errors(tuple(tree for tree, _ in rows), unknowns)
    for (_, label), error in zip(rows, errors, strict=True):
        if error is not None:
            message = f"Cannot extract supported linear tensor operators for {label!r}."
            raise BiltLinearBlockError(message) from operator_analysis_error(error)


def operator_analysis_error(error: OperatorFailure) -> AffineAnalysisError:
    """Translate a native rejection without losing the offending source tree."""
    kind, tree = error
    if kind == "selection":
        return AffineAnalysisError("Linear unknown selections require a literal position or coordinate.")
    if kind == "unsupported":
        return AffineAnalysisError(f"Unsupported unknown-dependent linear operator: {tree!s}.")
    message = f"Unexpected native tensor operator diagnostic: {kind!r}."
    raise RuntimeError(message)


def validate_linear_operators(trees: tuple[Tree, ...], symbols: frozenset[str]) -> None:
    """Validate standalone expressions with the same native operator pass."""
    from bilt.symbolic._native_ir import NativeExpressionGraph  # noqa: PLC0415 - lazy native compiler import

    for error in NativeExpressionGraph.from_trees(trees).operator_errors(symbols):
        if error is not None:
            raise operator_analysis_error(error)


def linear_operator_rows(linear: LinearBlock) -> tuple[Tree, ...]:
    """Reconstruct pointwise linear actions for a joint layout with explicit hints."""
    rows = []
    for row in linear.coefficients:
        tree = zero()
        for coefficient, name in zip(row, linear.unknowns, strict=True):
            tree = add(tree, multiply(coefficient, symbol_tree(name)))
        rows.append(tree)
    return tuple(rows)
