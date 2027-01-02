"""Coordinate incidence for the mixed displacement/force formulation of a 1D rod."""

import pytest

from bilt.core._domain_registry import DomainRegistry
from bilt.core._structural_analysis._compact_incidence import UnknownCoordinate, build_compact_incidence
from bilt.core._structural_analysis._coordinate_planning import plan_coordinates
from bilt.symbolic._atoms import ADD, MUL, NEG
from bilt.symbolic._axes import axis, coordinate_axis
from bilt.symbolic._domains import domain
from bilt.symbolic._tree import Tree, equality_tree, int_tree, isel_tree, symbol_tree

NODE = axis("node")
ELEMENT = axis("element")


@pytest.mark.parametrize("count", (2, 4, 16))
def test_fixed_end_rod_has_sparse_complete_coordinate_incidence(count: int) -> None:
    u = symbol_tree("u")
    extension = symbol_tree("extension")
    force = symbol_tree("force")
    load = symbol_tree("load")

    # The fixed positional selections establish a reference for a future
    # resolution-independent gather/scatter implementation of the same stencil.
    compatibility = tuple(
        equality_tree(
            isel_tree(extension, ELEMENT, int_tree(i)),
            Tree(
                ADD,
                (
                    isel_tree(u, NODE, int_tree(i + 1)),
                    Tree(NEG, (isel_tree(u, NODE, int_tree(i)),)),
                ),
            ),
        )
        for i in range(count)
    )
    constitutive = equality_tree(force, Tree(MUL, (symbol_tree("stiffness"), extension)))
    equilibrium = tuple(
        equality_tree(
            isel_tree(load, NODE, int_tree(i)),
            Tree(
                ADD,
                (
                    isel_tree(force, ELEMENT, int_tree(i - 1)),
                    Tree(NEG, (isel_tree(force, ELEMENT, int_tree(i)),)),
                ),
            ),
        )
        for i in range(1, count)
    )
    boundary = (
        equality_tree(isel_tree(u, NODE, int_tree(0)), symbol_tree("left")),
        equality_tree(isel_tree(u, NODE, int_tree(count)), symbol_tree("right")),
    )
    incidence = build_compact_incidence(
        (*compatibility, constitutive, *equilibrium, *boundary),
        {"u": domain(NODE), "extension": domain(ELEMENT), "force": domain(ELEMENT)},
        {"stiffness": domain(ELEMENT), "load": domain(NODE), "left": domain(), "right": domain()},
    )
    registry = DomainRegistry()
    registry.bind_axis(coordinate_axis(NODE, range(count + 1)))
    registry.bind_axis(coordinate_axis(ELEMENT, range(count)))

    for i in range(count):
        assert incidence.residuals[i].dependencies((), registry) == {
            UnknownCoordinate("extension", (i,)),
            UnknownCoordinate("u", (i,)),
            UnknownCoordinate("u", (i + 1,)),
        }
        assert incidence.residuals[count].dependencies((i,), registry) == {
            UnknownCoordinate("extension", (i,)),
            UnknownCoordinate("force", (i,)),
        }
    for i in range(1, count):
        assert incidence.residuals[count + i].dependencies((), registry) == {
            UnknownCoordinate("force", (i - 1,)),
            UnknownCoordinate("force", (i,)),
        }
    assert incidence.residuals[-2].dependencies((), registry) == {UnknownCoordinate("u", (0,))}
    assert incidence.residuals[-1].dependencies((), registry) == {UnknownCoordinate("u", (count,))}

    graph = incidence.materialize(registry)
    assert len(graph.unknowns) == 3 * count + 1
    assert len(graph.residuals) == len(graph.unknowns)
    assert sum(map(len, graph.native.rows())) == 7 * count
    # Structural completeness is necessary but does not establish numerical rank.
    targets = frozenset(graph.unknowns)
    plan = plan_coordinates(incidence, registry, targets)
    assert {step.output for block in plan.blocks for step in block} == targets
