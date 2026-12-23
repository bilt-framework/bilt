__all__ = ["FullIncidenceGraph"]

import typing
from types import MappingProxyType

from bilt._native import NativeIncidence
from bilt.core._equation import BasicEquation
from bilt.core._sub_system import SubSystemConstituent
from bilt.core._transform import BasicTransform

if typing.TYPE_CHECKING:
    import collections.abc

    from bilt._native import NativeLocalScope, NativeScopeCache
    from bilt.core._model_constituent import BiltModelConstituent


class FullIncidenceGraph:
    """Native immutable local topology with an exact source-identity sidecar."""

    def __init__(self, constituents: collections.abc.Iterable[BiltModelConstituent]) -> None:
        self.constituents = tuple(constituents)
        self.self_reading_transforms: list[int] = []
        payloads: list[str | BiltModelConstituent] = []
        named_nodes: list[tuple[str, int]] = []
        source_nodes: dict[int, int] = {}
        attribute_nodes: dict[str, int] = {}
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
            is_child = isinstance(constituent, SubSystemConstituent)
            named_nodes.append(
                (constituent.__bilt_name__ if is_child else "", source_nodes.setdefault(id(constituent), node))
            )
            connected: list[int] = []
            # Keep the interleaved IDs and incidence insertion order used by
            # the existing matching algorithm; only ownership changes here.
            for name in sorted(attributes):
                if name not in attribute_nodes:
                    attribute_nodes[name] = len(payloads)
                    named_nodes.append((name, len(payloads)))
                    payloads.append(name)
                connected.append(attribute_nodes[name])
            output = attribute_nodes[constituent.__bilt_name__] if isinstance(constituent, BasicTransform) else None
            if isinstance(constituent, BasicTransform) and constituent.__bilt_name__ in constituent.__bilt_parameters__:
                self.self_reading_transforms.append(node)
            rows.append((node, connected, output, is_child))
        self.attribute_nodes = MappingProxyType(attribute_nodes)
        self._payloads = tuple(payloads)
        self._source_nodes = source_nodes
        # Matching keeps interleaved model IDs. Settlement and block ordering
        # use dense ranks in the same qualified-name order as the planner.
        self.planning_names = tuple(sorted(attribute_nodes))
        self.planning_ids = MappingProxyType({name: rank for rank, name in enumerate(self.planning_names)})
        self.native = NativeIncidence(
            len(payloads),
            [attribute_nodes[name] for name in self.planning_names],
            rows,
            named_nodes,
            self.self_reading_transforms,
        )

    def payload(self, node: int) -> str | BiltModelConstituent:
        return self._payloads[node]

    def constituent(self, node: int) -> BiltModelConstituent:
        return typing.cast("BiltModelConstituent", self._payloads[node])

    def source_id(self, operation: BiltModelConstituent) -> int | None:
        """Return the canonical row ID for an original Python operation."""
        return self._source_nodes.get(id(operation))

    def attribute(self, node: int) -> str:
        return typing.cast("str", self._payloads[node])

    def scope_nodes(
        self, supplied: frozenset[str], targets: frozenset[str], cache: NativeScopeCache | None
    ) -> NativeLocalScope:
        """One native query; unknown external names remain in the caller's boundary."""
        return self.native.indexed_scope(
            [self.attribute_nodes[name] for name in supplied if name in self.attribute_nodes],
            [self.attribute_nodes[name] for name in targets if name in self.attribute_nodes],
            cache,
        )
