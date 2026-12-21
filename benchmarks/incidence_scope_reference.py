"""Independent Python/rustworkx structural scope oracle over indexed rows."""

# ruff: noqa: INP001 - benchmark/reference helper, not an installed package

import rustworkx as rx

type Row = tuple[int, list[int], int | None, bool]
type Scope = tuple[list[int], list[tuple[int, list[int], list[int]]], list[int]]


class ReferenceIncidence:
    """The former graph-based walk, preserving row and port order in results."""

    def __init__(self, node_count: int, attributes: list[int], rows: list[Row]) -> None:
        """Construct the reference graph from the original row order."""
        self.graph = rx.PyGraph(multigraph=False)
        self.graph.add_nodes_from(range(node_count))
        self.attributes = frozenset(attributes)
        self.rows = {node: (connected, output, child) for node, connected, output, child in rows}
        for node, connected, _, _ in rows:
            for attribute in connected:
                self.graph.add_edge(node, attribute, None)

    def scope(self, supplied: list[int], targets: list[int]) -> Scope:
        """Walk only unknown ports, stopping at transforms and children."""
        known = set(supplied)
        visible = set(targets)
        visited: set[int] = set()
        selected: set[int] = set()
        required: dict[int, set[int]] = {}
        pending = list(targets)
        while pending:
            attribute = pending.pop()
            if attribute in visited or attribute in known:
                continue
            visited.add(attribute)
            for node in self.graph.neighbors(attribute):
                connected, output, child = self.rows[node]
                if child:
                    required.setdefault(node, set()).add(attribute)
                    continue
                if output is not None and output != attribute:
                    continue
                if node in selected:
                    continue
                selected.add(node)
                visible.update(connected)
                pending.extend(set(connected) - known)
        return (
            [node for node in self.rows if node in selected],
            [
                (node, [port for port in connected if port in known], sorted(required[node]))
                for node, (connected, _, _) in self.rows.items()
                if node in required
            ],
            sorted(visible),
        )
