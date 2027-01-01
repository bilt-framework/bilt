"""Native incidence errors translated at the Python boundary."""

import pytest

from bilt._native import NativeIncidence


def test_native_incidence_translates_invalid_row_table_to_value_error() -> None:
    with pytest.raises(ValueError, match="Duplicate attribute"):
        NativeIncidence(2, [0], [(1, [0, 0], None, False)])


def test_native_incidence_rejects_row_and_out_of_range_scope_ids() -> None:
    graph = NativeIncidence(2, [0], [(1, [0], None, False)])
    with pytest.raises(ValueError, match="non-attribute"):
        graph.scope([], [1])
    with pytest.raises(ValueError, match="non-attribute"):
        graph.scope([2], [0])
