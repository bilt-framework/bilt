import pytest

from bilt import equation, transform
from bilt.core._structural_analysis._causalization_block_solver._errors import (
    BiltOverconstrainedError,
    BiltUnderconstrainedError,
)
from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import FullIncidenceGraph
from bilt.core._structural_analysis._causalization_block_solver._structural_validation import validate_local_structure


def test_local_validation_translates_native_partition_and_diagnostics() -> None:
    @transform
    def x(a: float) -> float:
        return a + 1

    @equation
    def another(a: float, x: float) -> bool:
        return x == a + 1

    incidence = FullIncidenceGraph([x])
    supplied = frozenset({incidence.attribute_nodes["a"]})
    partition = validate_local_structure(incidence, supplied)
    assert partition.well_determined == {0, incidence.attribute_nodes["x"]}
    with pytest.raises(BiltUnderconstrainedError, match="a, x"):
        validate_local_structure(incidence, frozenset())

    competing = FullIncidenceGraph([x, another])
    with pytest.raises(BiltOverconstrainedError, match="another"):
        validate_local_structure(competing, frozenset({competing.attribute_nodes["a"]}))
