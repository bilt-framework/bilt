"""Reuse compiler work across related model evaluations."""

from contextlib import contextmanager
from typing import TYPE_CHECKING

from bilt._backend._in_process_python_mixin import equation_code_scope
from bilt.core._structural_analysis._causalization_block_solver._route_cache import route_cache_scope
from bilt.core._structural_analysis._causalization_block_solver._structural_cache import structural_cache_scope

if TYPE_CHECKING:
    from collections.abc import Generator


@contextmanager
def evaluation_batch() -> Generator[None]:
    """Reuse structural inspections, child routes and Python equation code within a batch."""
    with structural_cache_scope(), route_cache_scope(), equation_code_scope():
        yield
