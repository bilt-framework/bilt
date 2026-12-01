"""Shared recognition of obsolete public API usage."""

import ast
import typing
from dataclasses import dataclass, field

if typing.TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from bilt._tooling.migrate.engine import MigrationNode
    from bilt._tooling.source.lexical import LexicalVisitor
    from bilt._tooling.source.objects import ObjectVisitor

QUANTITY_TYPES = frozenset({"bilt.Quantity", "bilt.units.Quantity"})
QUANTITY_TENSOR = "bilt.QuantityTensor"
TENSOR = "bilt.Tensor"
QUANTITY_KINDS = QUANTITY_TYPES | {QUANTITY_TENSOR}

CONSTRUCTORS = {
    "bilt.Quantity": "multiply a number by a unit, e.g. 2.0 * meter",
    "bilt.units.Quantity": "multiply a number by a unit, e.g. 2.0 * meter",
    "bilt.QuantityTensor": "use tensor(..., unit=...)",
    "bilt.Tensor": "use tensor(...)",
    "bilt.Number": "use a plain number or tensor(...)",
    "bilt.Tensor.scalar": "use tensor(value), or tensor(value, unit=...)",
}


def obsolete_constructor(node: ast.expr, context: LexicalVisitor) -> str | None:
    """Resolve constructor references without inferring the types of values."""
    if not isinstance(node, ast.Call):
        return None
    kind = context.resolve(node.func)
    return kind if kind in CONSTRUCTORS else None


def constructor_message(kind: str) -> str:
    return f"Obsolete constructor {kind}; {CONSTRUCTORS[kind]} instead."


@dataclass(frozen=True, slots=True)
class Rename:
    """A recognised obsolete identifier, independent of its consumer."""

    node: ast.alias | ast.Attribute | ast.keyword
    old: str
    new: str
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class ApiRenames:
    """Qualified rename specifications; never match on an unqualified spelling alone."""

    symbols: Mapping[str, str] = field(default_factory=dict)
    members: Mapping[tuple[str, str], str] = field(default_factory=dict)
    keywords: Mapping[tuple[str, str], str] = field(default_factory=dict)

    def matches(self, node: MigrationNode, context: ObjectVisitor) -> Iterator[Rename]:
        if isinstance(node, ast.ImportFrom) and not node.level:
            for alias in node.names:
                if (new := self.symbols.get(f"{node.module}.{alias.name}")) is not None:
                    yield Rename(alias, alias.name, new)
        elif isinstance(node, ast.Attribute):
            reference = context.resolve(node)
            new = self.symbols.get(reference) if reference is not None else None
            if new is None and (owner := context.object_kind(node.value)) is not None:
                new = self.members.get((owner, node.attr))
            if new is not None:
                yield Rename(node, node.attr, new)
        elif isinstance(node, ast.Call) and (reference := _call_reference(node, context)) is not None:
            yield from self._keyword_matches(node, reference)

    def _keyword_matches(self, node: ast.Call, reference: str) -> Iterator[Rename]:
        names = {keyword.arg for keyword in node.keywords}
        for keyword in node.keywords:
            if keyword.arg is None or (new := self.keywords.get((reference, keyword.arg))) is None:
                continue
            reason = "review conflicting or unpacked keywords manually" if new in names or None in names else None
            yield Rename(keyword, keyword.arg, new, reason)


def _call_reference(node: ast.Call, context: ObjectVisitor) -> str | None:
    """Resolve a function or a method on a known object."""
    reference = context.resolve(node.func)
    if reference is None and isinstance(node.func, ast.Attribute):
        owner = context.object_kind(node.func.value)
        if owner is not None:
            return f"{owner}.{node.func.attr}"
    return reference
