"""Structural matching with prescribed and requested tensor coordinates."""

import pytest

from bilt import coordinate_offset, preview, tensor
from bilt.core._domain_registry import DomainRegistry
from bilt.core._structural_analysis._compact_incidence import (
    BiltCompactIncidenceError,
    ResidualCoordinate,
    UnknownCoordinate,
    build_compact_incidence,
)
from bilt.core._structural_analysis._coordinate_planning import plan_coordinates
from bilt.symbolic._atoms import ADD, MUL
from bilt.symbolic._axes import axis, coordinate_axis
from bilt.symbolic._domains import domain
from bilt.symbolic._expressions import tensor_symbol_expr
from bilt.symbolic._tree import Tree, equality_tree, int_tree, isel_tree, symbol_tree

NODE = axis("node")
BRANCH = axis("branch")


def test_known_coordinates_leave_independent_boundary_residuals() -> None:
    x = symbol_tree("x")
    incidence = build_compact_incidence(
        (
            equality_tree(isel_tree(x, NODE, int_tree(0)), symbol_tree("first")),
            equality_tree(isel_tree(x, NODE, int_tree(1)), symbol_tree("second")),
            equality_tree(isel_tree(x, NODE, int_tree(2)), symbol_tree("third")),
        ),
        {"x": domain(NODE)},
        dict.fromkeys(("first", "second", "third"), domain()),
    )
    bindings = DomainRegistry()
    bindings.bind_axis(coordinate_axis(NODE, ("left", "middle", "right")))
    known = frozenset((UnknownCoordinate("x", (0,)), UnknownCoordinate("x", (2,))))
    target = UnknownCoordinate("x", (1,))
    plan = plan_coordinates(incidence, bindings, frozenset((target,)), known_coordinates=known)
    assert tuple(step.output for block in plan.blocks for step in block) == (target,)
    assert plan.known_only_residuals == (ResidualCoordinate(0, ()), ResidualCoordinate(2, ()))
    assert not plan_coordinates(incidence, bindings, known, known_coordinates=known).blocks
    with pytest.raises(BiltCompactIncidenceError, match="outside"):
        plan_coordinates(
            incidence, bindings, frozenset((target,)), known_coordinates=frozenset((UnknownCoordinate("x", (3,)),))
        )


def test_coordinate_recurrence_is_not_a_tensor_cycle() -> None:
    x = symbol_tree("x")
    equations = tuple(
        equality_tree(
            isel_tree(x, NODE, int_tree(index)),
            Tree(ADD, (isel_tree(x, NODE, int_tree(index - 1)), symbol_tree("increment"))),
        )
        for index in range(1, 4)
    )
    incidence = build_compact_incidence(equations, {"x": domain(NODE)}, {"increment": domain()})
    bindings = DomainRegistry()
    bindings.bind_axis(coordinate_axis(NODE, ("initial", "climb", "cruise", "descent")))
    plan = plan_coordinates(
        incidence,
        bindings,
        frozenset((UnknownCoordinate("x", (2,)),)),
        known_coordinates=frozenset((UnknownCoordinate("x", (0,)),)),
    )
    assert tuple(tuple(step.output for step in block) for block in plan.blocks) == (
        (UnknownCoordinate("x", (1,)),),
        (UnknownCoordinate("x", (2,)),),
    )
    with pytest.raises(BiltCompactIncidenceError, match="well-determined"):
        plan_coordinates(incidence, bindings, frozenset((UnknownCoordinate("x", (2,)),)))


def test_bridge_coordinate_constraints_have_a_square_structural_route() -> None:
    # Full node and branch domains. The input potential and injection each
    # prescribe only two coordinates; the opposite coordinates are unknown.
    with preview("coordinate_connectivity"):
        start = tensor({"UL": "supply", "LL": "left", "UR": "supply", "LR": "right", "G": "left"}, over=BRANCH)
        end = tensor({"UL": "left", "LL": "ground", "UR": "right", "LR": "ground", "G": "right"}, over=BRANCH)
        potential = tensor_symbol_expr("potential")
        current = tensor_symbol_expr("current")
        voltage = tensor_symbol_expr("voltage")
        equations = (
            equality_tree(voltage.tree, (potential.sel(NODE, start) - potential.sel(NODE, end)).tree),
            equality_tree(voltage.tree, Tree(MUL, (current.tree, symbol_tree("resistance")))),
            equality_tree(
                symbol_tree("injection"),
                (current.sum(BRANCH, group_by=start, into=NODE) - current.sum(BRANCH, group_by=end, into=NODE)).tree,
            ),
        )
    incidence = build_compact_incidence(
        equations,
        {"potential": domain(NODE), "injection": domain(NODE), "current": domain(BRANCH), "voltage": domain(BRANCH)},
        {"resistance": domain(BRANCH)},
    )
    bindings = DomainRegistry()
    bindings.bind_axis(coordinate_axis(NODE, ("supply", "left", "right", "ground")))
    bindings.bind_axis(coordinate_axis(BRANCH, ("UL", "LL", "UR", "LR", "G")))
    known = frozenset(
        (
            UnknownCoordinate("potential", (0,)),
            UnknownCoordinate("potential", (3,)),
            UnknownCoordinate("injection", (1,)),
            UnknownCoordinate("injection", (2,)),
        )
    )
    target = UnknownCoordinate("current", (4,))
    plan = plan_coordinates(incidence, bindings, frozenset((target,)), known_coordinates=known)
    outputs = {step.output for block in plan.blocks for step in block}
    assert target in outputs
    assert not outputs & known
    assert UnknownCoordinate("potential", (1,)) in outputs
    assert UnknownCoordinate("potential", (2,)) in outputs


@pytest.mark.parametrize("count", (2, 4, 16))
def test_fixed_end_rod_plans_partially_prescribed_coordinates(count: int) -> None:
    element = axis("element")
    u = tensor_symbol_expr("u")
    extension = tensor_symbol_expr("extension")
    force = tensor_symbol_expr("force")
    with preview("coordinate_connectivity"):
        left = coordinate_offset(element)
        right = coordinate_offset(element, offset=1)
        equations = (
            equality_tree(extension.tree, (u.sel(NODE, right) - u.sel(NODE, left)).tree),
            equality_tree(force.tree, Tree(MUL, (symbol_tree("stiffness"), extension.tree))),
            equality_tree(
                symbol_tree("load"),
                (force.sum(element, group_by=right, into=NODE) - force.sum(element, group_by=left, into=NODE)).tree,
            ),
        )
    incidence = build_compact_incidence(
        equations,
        {"u": domain(NODE), "extension": domain(element), "force": domain(element), "load": domain(NODE)},
        {"stiffness": domain(element)},
    )
    bindings = DomainRegistry()
    bindings.bind_axis(coordinate_axis(NODE, range(count + 1)))
    bindings.bind_axis(coordinate_axis(element, range(count)))
    known = frozenset(
        (
            UnknownCoordinate("u", (0,)),
            UnknownCoordinate("u", (count,)),
            *(UnknownCoordinate("load", (i,)) for i in range(1, count)),
        )
    )
    targets = (
        frozenset(
            UnknownCoordinate(name, (i,))
            for name, size in (("u", count + 1), ("extension", count), ("force", count), ("load", count + 1))
            for i in range(size)
        )
        - known
    )
    plan = plan_coordinates(incidence, bindings, targets, known_coordinates=known)
    outputs = tuple(step.output for block in plan.blocks for step in block)
    assert frozenset(outputs) == targets
    assert len(outputs) == len(targets)
    assert not plan.known_only_residuals
