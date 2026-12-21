"""Legacy candidate graph allocation and weighted matching oracle."""

# ruff: noqa: INP001 - benchmark helper, not an installed package

import rustworkx as rx
from incidence_scope_reference import Row  # noqa: TC002 - shared private table type


def reference_matching_graph(  # noqa: C901 - independent legacy algorithm
    node_count: int, rows: list[Row], supplied: list[int], self_reading: list[int]
) -> rx.PyGraph:
    """Reproduce the old stable allocation and weight assignment."""
    graph = rx.PyGraph(multigraph=False)
    graph.add_nodes_from([(node, None) for node in range(node_count)])
    graph.add_edges_from_no_data([(row, attr) for row, attributes, _, _ in rows for attr in attributes])
    known = set(supplied)
    row_parameters = {row: set(attributes) for row, attributes, _, _ in rows}
    transforms = {}
    for row, attributes, output, child in rows:
        if child:
            graph.remove_node(row)
            for attr in attributes:
                if attr not in known:
                    candidate = graph.add_node((row, attr))
                    graph.add_edge(candidate, attr, 0)
        elif output is not None:
            transforms[row] = output
            for neighbor in graph.neighbors(row):
                if neighbor != output:
                    graph.remove_edge(row, neighbor)
            if row not in self_reading:
                row_parameters[row].discard(output)
    graph.remove_nodes_from(supplied)
    for first, second in graph.edge_list():
        row, child_port = graph[first]
        if child_port is not None:
            weight = 0
        else:
            required = row_parameters[row] if row in transforms else row_parameters[row] - {second}
            weight = int(required <= known)
        graph.update_edge(first, second, weight)
    return graph


def reference_matching(graph: rx.PyGraph) -> set[tuple[int, int]]:
    """Use the pinned Python weighted matching wrapper as an oracle."""
    return {
        (min(first, second), max(first, second))
        for first, second in rx.max_weight_matching(graph, max_cardinality=True, weight_fn=lambda weight: weight)
    }
