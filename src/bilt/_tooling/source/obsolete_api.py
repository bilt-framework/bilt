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


_RUNTIME_CHECK_ARGS = 2


def _tensor_check(node: ast.expr, context: ObjectVisitor) -> bool:
    return (
        isinstance(node, ast.Call)
        and context.is_builtin_call(node, "isinstance")
        and not node.keywords
        and len(node.args) == _RUNTIME_CHECK_ARGS
        and context.resolve(node.args[1]) == TENSOR
    )


def _same_attribute(node: ast.expr, value: ast.Name, attribute: str) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == attribute
        and isinstance(node.value, ast.Name)
        and node.value.id == value.id
    )


def _quantity_magnitude_fallback(node: ast.expr, value: ast.Name, context: ObjectVisitor) -> bool:
    if not isinstance(node, ast.IfExp) or not isinstance(node.test, ast.Call):
        return False
    test = node.test
    return (
        context.is_builtin_call(test, "isinstance")
        and not test.keywords
        and len(test.args) == _RUNTIME_CHECK_ARGS
        and isinstance(test.args[0], ast.Name)
        and test.args[0].id == value.id
        and context.resolve(test.args[1]) in QUANTITY_TYPES
        and _same_attribute(node.body, value, "value")
        and isinstance(node.orelse, ast.Name)
        and node.orelse.id == value.id
    )


def _shape_fallback(parent: ast.IfExp, value: ast.Name, context: ObjectVisitor) -> bool:
    """Recognise direct shape dispatch, not arbitrary code in a guarded branch."""
    fallback = parent.orelse
    if _same_attribute(parent.body, value, "domain"):
        return (
            isinstance(fallback, ast.Call)
            and not fallback.args
            and not fallback.keywords
            and context.resolve(fallback.func) == "bilt.Domain.scalar"
        )
    if _same_attribute(parent.body, value, "shape"):
        return isinstance(fallback, ast.Tuple) and not fallback.elts
    if _same_attribute(parent.body, value, "ndim"):
        return isinstance(fallback, ast.Constant) and type(fallback.value) is int and fallback.value == 0
    if _same_attribute(parent.body, value, "values"):
        return _quantity_magnitude_fallback(fallback, value, context)
    return False


def tensor_runtime_check(node: ast.expr, context: ObjectVisitor) -> bool | None:
    """Return True for a legacy broad check, False for review, None if unrelated.

    Mixed annotations provide explicit evidence. Otherwise only match a direct
    tensor-property conditional with a recognised scalar fallback. This is a
    narrow migration heuristic, not general type inference.
    """
    if not isinstance(node, ast.Call) or not _tensor_check(node, context):
        return None
    value = node.args[0]
    if not isinstance(value, ast.Name):
        return False
    members = context.scope.parameter_members.get(value.id, set())
    if TENSOR in members and members & QUANTITY_KINDS:
        return True
    if members or context.object_kind(value) in {TENSOR, "bilt.Number"}:
        return False
    parent = context.parents.get(node)
    return isinstance(parent, ast.IfExp) and parent.test is node and _shape_fallback(parent, value, context)


@dataclass(frozen=True, slots=True)
class Rename:
    """A recognised obsolete identifier, independent of its consumer."""

    node: ast.alias | ast.Attribute | ast.keyword
    old: str
    new: str
    reason: str | None = None
    positional: tuple[ast.keyword, ...] | None = None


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
