from bilt import equation, transform
from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import FullIncidenceGraph


def test_native_incidence_import_retains_interleaved_source_identities() -> None:
    @equation
    def addition(a: float, b: float, c: float) -> bool:
        return a + b == c

    @transform
    def d(c: float) -> float:
        return c * 2

    incidence = FullIncidenceGraph([addition, d])
    assert incidence.attribute_nodes == {"a": 1, "b": 2, "c": 3, "d": 5}
    assert incidence.constituent(0) is addition
    assert incidence.constituent(4) is d
    assert incidence.native.edges() == [(0, 1), (0, 2), (0, 3), (4, 3), (4, 5)]
