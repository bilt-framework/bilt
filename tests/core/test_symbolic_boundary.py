"""Reuse symbolic dependency expansion without adding derivative equations."""

from fractions import Fraction

import pytest

from bilt import equation
from bilt.core._errors import BiltDefinitionError
from bilt.core._structural_analysis._causalization_block_solver._full_incidence_graph import FullIncidenceGraph
from bilt.core._symbolic_boundary import BoundaryResolver
from bilt.symbolic._algebra._polynomial import as_polynomial
from bilt.symbolic._tree import symbol_tree


@equation
def intermediate(intermediate: float, x: float, scale: float) -> bool:
    return intermediate == x * scale


@equation
def energy(energy: float, intermediate: float) -> bool:
    return energy == intermediate**2


def test_expansion_and_precise_source_provenance() -> None:
    resolver = BoundaryResolver(FullIncidenceGraph([intermediate, energy]), {"x", "scale"})
    tree, sources = resolver.expand_with_sources(symbol_tree("energy"))
    assert as_polynomial(tree).coefficients == {("scale", "scale", "x", "x"): Fraction(1)}
    assert sources == frozenset({"intermediate", "energy"})
    tree, sources = resolver.expand_with_sources(symbol_tree("intermediate"))
    assert as_polynomial(tree).coefficients == {("scale", "x"): Fraction(1)}
    assert sources == frozenset({"intermediate"})
    assert resolver.expand_with_sources(symbol_tree("x")) == (symbol_tree("x"), frozenset())


def test_boundary_holds_intermediate_constant() -> None:
    resolver = BoundaryResolver(FullIncidenceGraph([energy]), {"intermediate"})
    tree, sources = resolver.expand_with_sources(symbol_tree("energy"))
    assert as_polynomial(tree).coefficients == {("intermediate", "intermediate"): Fraction(1)}
    assert sources == frozenset({"energy"})


def test_undefined_quantity_is_not_assumed_independent() -> None:
    resolver = BoundaryResolver(FullIncidenceGraph([energy]), {"intermediate"})
    with pytest.raises(BiltDefinitionError, match="No ordinary equation defines"):
        resolver.expand(symbol_tree("unknown"))
