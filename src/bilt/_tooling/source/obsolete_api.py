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


_TENSOR_CHECK_ARGS = 2


def legacy_tensor_runtime_check(node: ast.expr, context: LexicalVisitor) -> bool | None:
    """Return True for explicit mixed parameter evidence, False for review, or None if unrelated."""
    if (
        not isinstance(node, ast.Call)
        or not context.is_builtin_call(node, "isinstance")
        or node.keywords
        or len(node.args) != _TENSOR_CHECK_ARGS
        or context.resolve(node.args[1]) != TENSOR
    ):
        return None
    value = node.args[0]
    members = context.scope.parameter_members.get(value.id, set()) if isinstance(value, ast.Name) else set()
    return TENSOR in members and bool(members & QUANTITY_KINDS)


@dataclass(frozen=True, slots=True)
class Rename:
    """A recognised obsolete identifier, independent of its consumer."""

    node: ast.alias | ast.Attribute | ast.keyword
    old: str
    new: str
    reason: str | None = None
    positional: tuple[ast.keyword, ...] | None = None
    suspected: bool = False

    @property
    def code(self) -> str:
        return "BILT108" if self.suspected else "BILT107"

    @property
    def message(self) -> str:
        if self.suspected and self.reason is not None:
            return self.reason
        replacement = (
            "pass the tensor arguments positionally" if self.positional is not None else f"use {self.new!r} instead"
        )
        return f"Obsolete API name {self.old!r}; {replacement}."


@dataclass(frozen=True, slots=True)
class ApiRenames:
    """Qualified rename specifications; never match on an unqualified spelling alone."""

    symbols: Mapping[str, str] = field(default_factory=dict)
    members: Mapping[tuple[str, str], str] = field(default_factory=dict)
    keywords: Mapping[tuple[str, str], str] = field(default_factory=dict)
    positional_keywords: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    def matches(self, node: MigrationNode, context: ObjectVisitor) -> Iterator[Rename]:
        if isinstance(node, ast.ImportFrom) and not node.level:
            for alias in node.names:
                if (new := self.symbols.get(f"{node.module}.{alias.name}")) is not None:
                    yield Rename(alias, alias.name, new)
        elif isinstance(node, ast.Attribute):
            owner = context.object_kind(node.value)
            new = self.symbols.get(f"{owner}.{node.attr}")
            if new is None and owner is not None:
                new = self.members.get((owner, node.attr))
            if new is not None:
                yield Rename(node, node.attr, new)
        elif isinstance(node, ast.Call) and (reference := _call_reference(node, context)) is not None:
            yield from self._keyword_matches(node, reference)

    def findings(self, node: MigrationNode, context: ObjectVisitor) -> Iterator[Rename]:
        """Recognise confirmed obsolete names and suspicious unresolved access."""
        yield from self.matches(node, context)
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "dims"
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "domain"
            and ("bilt.Domain", "dims") in self.members
            and context.has_bilt_import
            and context.object_kind(node.value) is None
        ):
            yield Rename(
                node,
                "dims",
                self.members["bilt.Domain", "dims"],
                reason=_unresolved_axis_reason(node.value.value, context),
                suspected=True,
            )

    def _keyword_matches(self, node: ast.Call, reference: str) -> Iterator[Rename]:
        if (parameters := self.positional_keywords.get(reference)) is not None:
            yield from _positional_matches(node, parameters)
            return
        names = {keyword.arg for keyword in node.keywords}
        for keyword in node.keywords:
            if keyword.arg is None or (new := self.keywords.get((reference, keyword.arg))) is None:
                continue
            reason = "review conflicting or unpacked keywords manually" if new in names or None in names else None
            yield Rename(keyword, keyword.arg, new, reason)


def _unresolved_axis_reason(receiver: ast.expr, context: ObjectVisitor) -> str:
    if context.object_kind(receiver) in QUANTITY_TYPES:
        return (
            "review unresolved .domain.dims access; quantity shape is not established; "
            "narrow to QuantityTensor before using .axes"
        )
    return "review unresolved .domain.dims access; use .axes for a Bilt domain"


def _positional_matches(node: ast.Call, parameters: tuple[str, ...]) -> Iterator[Rename]:
    """Only remove keyword labels when argument evaluation order is preserved."""
    for keyword in node.keywords:
        if keyword.arg != parameters[0]:
            continue
        if node.args or tuple(item.arg for item in node.keywords) != parameters:
            yield Rename(
                keyword,
                parameters[0],
                "axis",
                reason="review positional tensor arguments manually",
                positional=(),
            )
        else:
            yield Rename(keyword, parameters[0], "axis", positional=tuple(node.keywords))


def _call_reference(node: ast.Call, context: ObjectVisitor) -> str | None:
    """Resolve a function or a method on a known object."""
    reference = context.resolve(node.func)
    if reference is None and isinstance(node.func, ast.Attribute):
        owner = context.object_kind(node.func.value)
        if owner is not None:
            return f"{owner}.{node.func.attr}"
    return reference


# Public tensor-axis terminology. Physical unit dimensions are not obsolete.
AXIS_RENAMES = ApiRenames(
    symbols={
        "bilt.Dim": "Axis",
        "bilt.dim": "axis",
        "bilt.symbolic.Dim": "Axis",
        "bilt.symbolic.dim": "axis",
    },
    members={
        ("bilt.Domain", "dims"): "axes",
        ("bilt.CoordinateAxis", "dimension"): "axis",
    },
    keywords={
        ("bilt.Domain", "dims"): "axes",
        ("bilt.CoordinateAxis", "dimension"): "axis",
        ("bilt.coordinate_axis", "dimension"): "axis",
        ("bilt.symbolic.CoordinateAxis", "dimension"): "axis",
        ("bilt.symbolic.coordinate_axis", "dimension"): "axis",
    },
    positional_keywords={
        f"{owner}.{method}": parameters
        for owner in (TENSOR, QUANTITY_TENSOR)
        for method, parameters in {
            "sum": ("dim",),
            "mean": ("dim",),
            "min": ("dim",),
            "max": ("dim",),
            "prod": ("dim",),
            "isel": ("dim", "index"),
            "sel": ("dim", "coordinate"),
        }.items()
    },
)
