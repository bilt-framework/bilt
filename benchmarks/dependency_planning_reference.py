"""Independent Python/rustworkx oracle for the settled dependency planner."""

# ruff: noqa: INP001 - benchmark/reference helper, not an installed package

from typing import TYPE_CHECKING

import rustworkx as rx

if TYPE_CHECKING:
    from collections.abc import Mapping


def reference_dependency_plan(
    rows: Mapping[str, tuple[str, ...]], available: set[str], targets: tuple[str, ...]
) -> tuple[tuple[tuple[str, ...], bool], ...] | str:
    """Original closure and rustworkx condensation, independent of the native pass."""
    selected: set[str] = set()
    pending = list(targets)
    while pending:
        name = pending.pop()
        if name in available or name in selected:
            continue
        if name not in rows:
            return name
        selected.add(name)
        pending.extend(rows[name])
    graph = rx.PyDiGraph(multigraph=False)
    nodes = {name: graph.add_node(name) for name in sorted(selected)}
    for name in selected:
        for dependency in rows[name]:
            if dependency not in available:
                graph.add_edge(nodes[dependency], nodes[name], None)

    condensed = rx.PyDiGraph(multigraph=False)
    membership = {}
    for component in rx.strongly_connected_components(graph):
        names = tuple(sorted(graph[node] for node in component))
        cyclic = len(component) > 1 or graph.has_edge(component[0], component[0])
        block = condensed.add_node((names, cyclic))
        membership.update(dict.fromkeys(component, block))
    for source, target in graph.edge_list():
        if membership[source] != membership[target]:
            condensed.add_edge(membership[source], membership[target], None)
    return tuple(rx.lexicographical_topological_sort(condensed, lambda block: block[0][0]))
