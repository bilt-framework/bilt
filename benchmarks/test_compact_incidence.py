"""Benchmark compact symbolic incidence and bounded partial tensor planning."""

import typing

import numpy as np
import pytest
from pytest_benchmark.fixture import BenchmarkFixture  # noqa: TC002 - runtime fixture resolution

from bilt import (
    PYTHON_BACKEND,
    Implementation,
    Interface,
    Tensor,
    axis,
    coordinate_axis,
    domain,
    equation,
    field,
    preview,
    system,
    tensor,
)
from bilt.core._domain_registry import DomainRegistry
from bilt.core._structural_analysis._compact_incidence import build_compact_incidence
from bilt.symbolic._atoms import MUL
from bilt.symbolic._tree import Tree, equality_tree, sum_tree, symbol_tree

if typing.TYPE_CHECKING:
    from bilt.core._structural_analysis._coordinate_planning import CoordinatePlan

SOURCE = axis("source")
TARGET = axis("target")

EXPRESSION = equality_tree(
    sum_tree(Tree(MUL, (symbol_tree("A"), symbol_tree("x"))), SOURCE),
    symbol_tree("rhs"),
)
UNKNOWN_DOMAINS = {"x": domain(SOURCE)}
KNOWN_DOMAINS = {"A": domain(TARGET, SOURCE), "rhs": domain(TARGET)}


@pytest.mark.parametrize("size", (100, 1000, 10000))
def test_compact_incidence_scaling(benchmark: BenchmarkFixture, size: int) -> None:
    """Keep representation cost independent of a dense matrix's element count."""
    benchmark.group = "compact-structural-incidence"
    benchmark.extra_info["panels"] = size
    benchmark.extra_info["potential_dense_edges"] = size * size
    result = benchmark.pedantic(
        build_compact_incidence,
        args=((EXPRESSION,), UNKNOWN_DOMAINS, KNOWN_DOMAINS),
        rounds=5,
        iterations=1,
    )
    assert result.pattern_count == 1
    assert len(result.residuals) == 1
    assert result.residuals[0].domain == domain(TARGET)

    # Check a single row outside timing. This should be O(n), not O(n²).
    registry = DomainRegistry()
    registry.bind_axis(coordinate_axis(SOURCE, range(size)))
    registry.bind_axis(coordinate_axis(TARGET, range(size)))
    dependencies = result.residuals[0].dependencies((0,), registry)
    assert len(dependencies) == size


NODE = axis("node")
LAYOUT = domain(NODE)


@system
class Ports(metaclass=Interface):
    values: Tensor = field()
    result: Tensor = field()


@equation
def copy_values(values: typing.Annotated[Tensor, LAYOUT], result: typing.Annotated[Tensor, LAYOUT]) -> bool:
    return result == values


@pytest.mark.parametrize("size", (16, 128))
@pytest.mark.parametrize("phase", ("cold", "cached", "evaluate"))
def test_partial_coordinates(
    benchmark: BenchmarkFixture, request: pytest.FixtureRequest, size: int, phase: str
) -> None:
    """Prescribe alternate coordinates on each side of a pointwise equality."""
    axes = (coordinate_axis(NODE, range(size)),)
    with preview("coordinate_connectivity"):
        values = tensor({i: float(i) for i in range(0, size, 2)}, over=NODE, partial=True)
        result = tensor({i: float(i) for i in range(1, size, 2)}, over=NODE, partial=True)
    inputs: dict[str, object] = {"values": values, "result": result}
    implementation = Implementation(Ports, [copy_values])
    rounds = request.config.getoption("search_rounds")
    benchmark.group = f"partial-coordinates-{size}"
    benchmark.extra_info["phase"] = phase
    if phase == "evaluate":
        # A fresh instance prevents a previously computed tensor from answering the query.
        make = typing.cast("typing.Callable[..., Ports]", Ports)

        def evaluate() -> Tensor:
            return make(values=values, result=result, axes=axes).result

        with preview("coordinate_connectivity"), PYTHON_BACKEND, implementation:
            np.testing.assert_array_equal(evaluate().values, np.arange(size))
            actual = benchmark.pedantic(evaluate, rounds=rounds)
            np.testing.assert_array_equal(actual.values, np.arange(size))
        return

    def lookup() -> CoordinatePlan:
        return implementation.coordinate_plan(inputs, "result", axes=axes)

    if phase == "cold":

        def prepare() -> tuple[tuple[Implementation], dict[str, object]]:
            return (Implementation(Ports, [copy_values]),), {}

        plan = benchmark.pedantic(
            lambda model: model.coordinate_plan(inputs, "result", axes=axes), setup=prepare, rounds=rounds
        )
    else:
        expected = lookup()
        plan = benchmark.pedantic(lookup, rounds=rounds)
        assert plan is expected
    assert [step.output.indices for block in plan.blocks for step in block] == sorted(
        [(i,) for i in range(0, size, 2)], key=repr
    )
