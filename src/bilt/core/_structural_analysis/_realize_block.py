"""Realise coupled equation blocks through one compiler entry point."""

import typing

from bilt.core._structural_analysis._block_classification import classify_coupled_block
from bilt.core._structural_analysis._nonlinear_block import ResidualBlock
from bilt.core._structural_analysis._realize_linear import realize_linear_block
from bilt.core._structural_analysis._realize_nonlinear import realize_nonlinear_block

if typing.TYPE_CHECKING:
    from bilt._backend import Backend, BackendCallable
    from bilt.core._structural_analysis._plan import PlanBlock
    from bilt.core._structural_analysis._qualified_block import QualifiedBlock
    from bilt.symbolic._domains import Domain


def realize_coupled_block(
    block: PlanBlock | QualifiedBlock,
    backend: Backend,
    symbol_domains: dict[str, Domain],
    *,
    solution_name: str,
    allow_nonlinear: bool = False,
) -> tuple[BackendCallable, ...]:
    """Compile the selected formulation and its projections onto output ports."""
    formulation = classify_coupled_block(block, allow_nonlinear=allow_nonlinear)
    if isinstance(formulation, ResidualBlock):
        return realize_nonlinear_block(formulation, backend, symbol_domains, solution_name=solution_name)
    return realize_linear_block(formulation, backend, symbol_domains, solution_name=solution_name)
