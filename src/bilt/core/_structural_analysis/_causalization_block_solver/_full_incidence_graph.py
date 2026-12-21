__all__ = ["FullIncidenceGraph"]

import typing
from functools import cached_property
from types import MappingProxyType

import rustworkx as rx

from bilt._native import NativeIncidence
from bilt.core._equation import BasicEquation
from bilt.core._sub_system import SubSystemConstituent
from bilt.core._transform import BasicTransform

if typing.TYPE_CHECKING:
    import collections.abc

    from bilt.core._model_constituent import BiltModelConstituent


type IncidenceScope = tuple[list[int], list[tuple[int, list[int], list[int]]], list[int]]


class FullIncidenceGraph:
    """Native immutable local topology with an exact source-identity sidecar."""

    def __init__(self, constituents: collections.abc.Iterable[BiltModelConstituent]) -> None:
        self.constituents = tuple(constituents)
        payloads: list[str | BiltModelConstituent] = []
        attribute_nodes: dict[str, int] = {}
        constituent_nodes: list[int] = []
        rows: list[tuple[int, list[int], int | None, bool]] = []
        for constituent in self.constituents:
            match constituent:
                case BasicTransform():
                    attributes = {*constituent.__bilt_parameters__, constituent.__bilt_name__}
                case BasicEquation() | SubSystemConstituent():
                    attributes = set(constituent.__bilt_parameters__)
                case _:
                    msg = f"Unsupported constituent type: {type(constituent)}"
                    raise NotImplementedError(msg)
            node = len(payloads)
            payloads.append(constituent)
            constituent_nodes.append(node)
            connected: list[int] = []
            # Keep the interleaved IDs and incidence insertion order used by
            # the existing matching algorithm; only ownership changes here.
            for name in sorted(attributes):
                if name not in attribute_nodes:
                    attribute_nodes[name] = len(payloads)
                    payloads.append(name)
                connected.append(attribute_nodes[name])
            output = attribute_nodes[constituent.__bilt_name__] if isinstance(constituent, BasicTransform) else None
            rows.append((node, connected, output, isinstance(constituent, SubSystemConstituent)))
        self.attribute_nodes = MappingProxyType(attribute_nodes)
        self.constituent_nodes = tuple(constituent_nodes)
        self._payloads = tuple(payloads)
        self.native = NativeIncidence(len(payloads), list(attribute_nodes.values()), rows)

    def constituent(self, node: int) -> BiltModelConstituent:
        return typing.cast("BiltModelConstituent", self._payloads[node])

    def attribute(self, node: int) -> str:
        return typing.cast("str", self._payloads[node])

    def scope_nodes(self, supplied: frozenset[str], targets: frozenset[str]) -> IncidenceScope:
        """One native query; unknown external names remain in the caller's boundary."""
        return self.native.scope(
            [self.attribute_nodes[name] for name in supplied if name in self.attribute_nodes],
            [self.attribute_nodes[name] for name in targets if name in self.attribute_nodes],
        )

    @cached_property
    def graph(self) -> rx.PyGraph:
        """Read-only-by-convention legacy matching view; callers mutate copies."""
        graph = rx.PyGraph(multigraph=False)
        graph.add_nodes_from(self._payloads)
        graph.add_edges_from_no_data(self.native.edges())
        return graph
