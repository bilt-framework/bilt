"""Previous Python graph-based producer hints, retained for parity checks."""


# ruff: noqa: INP001 - benchmark helper, not an installed package

from typing import TYPE_CHECKING

import rustworkx as rx

if TYPE_CHECKING:
    from collections.abc import Iterator


def reference_producer_hints(attribute_count: int, rows: list[list[int]]) -> Iterator[list[tuple[int, int]]]:
    """Yield closed coupled ancestor sets from one partial maximum matching."""
    graph = rx.PyGraph(multigraph=False)
    graph.add_nodes_from(range(attribute_count + len(rows)))
    for row, dependencies in enumerate(rows, start=attribute_count):
        for attribute in dependencies:
            graph.add_edge(row, attribute, None)
    assigned = {
        min(first, second): max(first, second) - attribute_count
        for first, second in rx.max_weight_matching(graph, max_cardinality=True)
    }
    dependencies_graph = rx.PyDiGraph(multigraph=False)
    nodes = {name: dependencies_graph.add_node(name) for name in sorted(assigned)}
    for output, row in assigned.items():
        for consumed in rows[row]:
            if consumed != output and consumed in nodes:
                dependencies_graph.add_edge(nodes[consumed], nodes[output], None)

    for component in rx.strongly_connected_components(dependencies_graph):
        if len(component) < 2:  # noqa: PLR2004 - only coupled blocks need a hint
            continue
        closure = set(component)
        for node in component:
            closure.update(rx.ancestors(dependencies_graph, node))
        names = {dependencies_graph[node] for node in closure}
        if any(set(rows[assigned[name]]) - names for name in names):
            continue
        yield sorted((name, assigned[name]) for name in names)
