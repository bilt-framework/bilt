"""Classify coupled blocks consistently in local and expanded planning."""

import typing

from bilt.core._structural_analysis._linear_block import BiltLinearBlockError
from bilt.core._structural_analysis._linear_operator import (
    extract_supported_linear_block,
    extract_supported_qualified_block,
)
from bilt.core._structural_analysis._nonlinear_block import ResidualBlock, extract_residual_block
from bilt.core._structural_analysis._qualified_block import QualifiedBlock

if typing.TYPE_CHECKING:
    from bilt.core._structural_analysis._linear_block import LinearBlock
    from bilt.core._structural_analysis._linear_operator import LinearOperatorBlock
    from bilt.core._structural_analysis._plan import PlanBlock


@typing.overload
def classify_coupled_block(
    block: PlanBlock | QualifiedBlock, *, native_dependencies: bool = False
) -> LinearBlock | LinearOperatorBlock: ...


@typing.overload
def classify_coupled_block(
    block: PlanBlock | QualifiedBlock, *, allow_nonlinear: bool, native_dependencies: bool = False
) -> LinearBlock | LinearOperatorBlock | ResidualBlock: ...


def classify_coupled_block(
    block: PlanBlock | QualifiedBlock, *, allow_nonlinear: bool = False, native_dependencies: bool = False
) -> LinearBlock | LinearOperatorBlock | ResidualBlock:
    """Select a supported mathematical formulation without compiling or evaluating it.

    Preserve local and qualified equation identity, and prefer the existing
    pointwise affine representation to a general linear tensor operator.
    """
    try:
        if isinstance(block, QualifiedBlock):
            return extract_supported_qualified_block(block, native_dependencies=native_dependencies)
        return extract_supported_linear_block(block, native_dependencies=native_dependencies)
    except BiltLinearBlockError:
        if allow_nonlinear and (residual := extract_residual_block(block)) is not None:
            return residual
        raise
