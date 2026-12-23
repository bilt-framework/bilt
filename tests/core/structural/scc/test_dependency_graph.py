"""Exception translation at the dependency-planning binding."""

import pytest

from bilt._native import plan_dependencies


def test_invalid_native_dependency_id_raises_value_error() -> None:
    with pytest.raises(ValueError, match="unknown attribute ID"):
        plan_dependencies([[1]], [], [0])
