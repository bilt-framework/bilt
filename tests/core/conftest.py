"""Common backend fixture for core execution and solver tests."""

import typing

import pytest

from bilt._backend._jax._backend import JAX_BACKEND
from bilt._backend._python._backend import PYTHON_BACKEND
from bilt.symbolic._compiler_session import symbolic_compiler_scope

if typing.TYPE_CHECKING:
    from collections.abc import Iterator

    from bilt._backend import Backend


@pytest.fixture(params=(PYTHON_BACKEND, JAX_BACKEND), ids=("python", "jax"))
def backend(request: pytest.FixtureRequest) -> Backend:
    """Check backend-sensitive core behaviour against both implementations."""
    return request.param


@pytest.fixture(params=(False, True), ids=("reference-compiler", "native-compiler"))
def compiler_strategy(request: pytest.FixtureRequest) -> Iterator[None]:
    """Opt individual integration tests into reference and native affine compilation.

    Keep the full backend matrix on the production default. Direct comparisons
    of classifications and diagnostics live in test_native_block_boundary.py.
    """
    with symbolic_compiler_scope(native_affine=request.param):
        yield
