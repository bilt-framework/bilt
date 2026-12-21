"""Classify coupled blocks consistently in local and expanded planning."""

import typing

from bilt.core._structural_analysis._compiler_session import BlockCompilerSession, current_block_compiler
from bilt.core._structural_analysis._linear_block import BiltLinearBlockError, LinearBlock, _BlockInput
from bilt.core._structural_analysis._linear_operator import (
    LinearOperatorBlock,
    extract_supported_linear_block,
    extract_supported_qualified_block,
)
from bilt.core._structural_analysis._nonlinear_block import ResidualBlock, extract_residual_block
from bilt.core._structural_analysis._qualified_block import QualifiedBlock
from bilt.symbolic._algebra._affine import AffineAnalysisError

if typing.TYPE_CHECKING:
    from bilt.core._structural_analysis._plan import PlanBlock


@typing.overload
def classify_coupled_block(block: PlanBlock | QualifiedBlock) -> LinearBlock | LinearOperatorBlock: ...


@typing.overload
def classify_coupled_block(
    block: PlanBlock | QualifiedBlock, *, allow_nonlinear: bool
) -> LinearBlock | LinearOperatorBlock | ResidualBlock: ...


def classify_coupled_block(
    block: PlanBlock | QualifiedBlock, *, allow_nonlinear: bool = False
) -> LinearBlock | LinearOperatorBlock | ResidualBlock:
    """Select a supported mathematical formulation without compiling or evaluating it.

    Preserve local and qualified equation identity, and prefer the existing
    pointwise affine representation to a general linear tensor operator.
    """
    try:
        compiler = current_block_compiler()
        if compiler is not None and compiler.native_affine:
            native = _classify_native(block, compiler)
            if native is not None:
                return native
        if isinstance(block, QualifiedBlock):
            return extract_supported_qualified_block(block)
        return extract_supported_linear_block(block)
    except BiltLinearBlockError:
        if allow_nonlinear and (residual := extract_residual_block(block)) is not None:
            return residual
        raise


def _classify_native(
    block: PlanBlock | QualifiedBlock, compiler: BlockCompilerSession
) -> LinearBlock | LinearOperatorBlock | None:
    """Translate a native verdict, retaining source identities and diagnostics.

    Invalid input or an indeterminate native result must replay the reference
    classifier in its original order. In particular an affine rejection before
    a malformed source row can change the reference diagnostic.
    """
    try:
        prepared = _BlockInput.from_block(block)
        rows = tuple(prepared.validated_rows())
    except BiltLinearBlockError:
        return None

    result = compiler.classify(tuple(row.tree for row in rows), prepared.unknowns)
    if result is None:
        return None
    if result.affine is not None:
        coefficients, rhs = result.affine
        return LinearBlock(block, prepared.unknowns, coefficients, rhs)

    first_rejection = next(status for status in result.affine_statuses if status != "affine")
    if first_rejection != "unsupported":
        return None

    for row, error in zip(rows, result.operator_errors, strict=True):
        if error is not None:
            kind, tree = error
            if kind == "selection":
                reason = "Linear unknown selections require a literal position or coordinate."
            elif kind == "unsupported":
                reason = f"Unsupported unknown-dependent linear operator: {tree!s}."
            else:
                return None
            message = f"Cannot extract supported linear tensor operators for {row.label!r}."
            raise BiltLinearBlockError(message) from AffineAnalysisError(reason)
    return LinearOperatorBlock(block, prepared.unknowns, tuple((row.tree.left, row.tree.right) for row in rows))
