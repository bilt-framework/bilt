"""Review shape-sensitive boundaries without guessing the intended model behaviour."""

import ast
import typing

from bilt._tooling.source.lexical import LexicalVisitor, import_entries
from bilt._tooling.source.objects import ObjectVisitor
from bilt._tooling.source.obsolete_api import QUANTITY_TENSOR, QUANTITY_TYPES

if typing.TYPE_CHECKING:
    from collections.abc import Iterator

_PAIR = 2
_NUMPY_BOUNDARIES = frozenset({"numpy.broadcast_to", "numpy.testing.assert_allclose"})


def _runtime_check(node: ast.expr, context: LexicalVisitor) -> str | None:
    if (
        isinstance(node, ast.Call)
        and context.is_builtin_call(node, "isinstance")
        and len(node.args) == _PAIR
        and not node.keywords
    ):
        return context.resolve(node.args[1])
    return None


def _quantity_receiver(node: ast.Attribute) -> ast.expr:
    receiver = node.value
    if (
        isinstance(receiver, ast.Call)
        and isinstance(receiver.func, ast.Attribute)
        and receiver.func.attr in {"convert_to", "cast_to"}
    ):
        return receiver.func.value
    return receiver


def _checks_receiver(test: ast.expr, receiver: ast.expr, context: LexicalVisitor, kinds: frozenset[str]) -> bool:
    return (
        isinstance(test, ast.Call)
        and _runtime_check(test, context) in kinds
        and ast.dump(test.args[0]) == ast.dump(receiver)
    )


class QuantityShapeReview(LexicalVisitor):
    """Identify magnitude uses that may require an explicit shape decision."""

    def __init__(self, source: str, tree: ast.Module) -> None:
        super().__init__(source, tree)
        self.notes: list[str] = []
        self.parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}

    @typing.override
    def unresolved_scope(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self.notes.append(f"{node.lineno}: review unresolved lexical scope manually")

    def _ancestors(self, node: ast.AST) -> Iterator[tuple[ast.AST, ast.AST]]:
        while (parent := self.parents.get(node)) is not None:
            yield node, parent
            if isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                return
            node = parent

    def _has_quantity_evidence(self, node: ast.Attribute, receiver: ast.expr) -> bool:
        if isinstance(receiver, ast.Name) and self.scope.parameter_members.get(receiver.id, set()) & QUANTITY_TYPES:
            return True
        for child, parent in self._ancestors(node):
            if (
                isinstance(parent, ast.If)
                and child in parent.body
                and isinstance(parent.test, ast.UnaryOp)
                and isinstance(parent.test.op, ast.Not)
                and _checks_receiver(parent.test.operand, receiver, self, frozenset({QUANTITY_TENSOR}))
            ):
                return True
            if not isinstance(child, ast.stmt):
                continue
            for _, suite in ast.iter_fields(parent):
                if not isinstance(suite, list) or child not in suite:
                    continue
                for statement in suite[: suite.index(child)]:
                    if isinstance(statement, ast.Assert) and _checks_receiver(
                        statement.test, receiver, self, QUANTITY_TYPES
                    ):
                        return True
        return False

    def _scalar_return(self, node: ast.Attribute) -> bool:
        if not isinstance(self.parents.get(node), ast.Return) or not self.builtin_visible("float"):
            return False
        for _, parent in self._ancestors(node):
            if isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef)):
                annotation = parent.returns
                return (isinstance(annotation, ast.Name) and annotation.id == "float") or (
                    isinstance(annotation, ast.Constant) and annotation.value == "float"
                )
        return False

    def _numpy_boundary(self, node: ast.Attribute) -> bool:
        parent = self.parents.get(node)
        if isinstance(parent, ast.keyword):
            parent = self.parents.get(parent)
        return isinstance(parent, ast.Call) and self.resolve(parent.func) in _NUMPY_BOUNDARIES

    @typing.override
    def visit(self, node: ast.AST) -> None:
        super().visit(node)
        if not isinstance(node, ast.Attribute) or node.attr != "value":
            return
        receiver = _quantity_receiver(node)
        parent = self.parents.get(node)
        if isinstance(parent, ast.Call) and self.is_builtin_call(parent, "float"):
            return
        if self._has_quantity_evidence(node, receiver) and (self._scalar_return(node) or self._numpy_boundary(node)):
            self.notes.append(
                f"{node.lineno}: review magnitude at scalar or NumPy boundary; explicitly narrow or extract the intended shape"
            )


def review_quantity_shapes(source: str) -> tuple[str, ...]:
    """Report syntactically identifiable shape-sensitive sites in migrated source."""
    tree = ast.parse(source)
    visitor = QuantityShapeReview(source, tree)
    visitor.visit(tree)
    return tuple(visitor.notes)


class AxisAccessReview(ObjectVisitor):
    """Report unresolved domain-axis access without guessing the receiver type."""

    def __init__(self, source: str, tree: ast.Module) -> None:
        super().__init__(source, tree)
        self.notes: list[str] = []

    @typing.override
    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.generic_visit(node)
        if (
            node.attr == "dims"
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "domain"
            and self.object_kind(node.value) is None
        ):
            self.notes.append(f"{node.lineno}: review unresolved .domain.dims access; use .axes for a Bilt domain")


def review_axis_access(source: str) -> tuple[str, ...]:
    """Flag suspicious unresolved chains only in files that import Bilt."""
    if ".dims" not in source:
        return ()
    tree = ast.parse(source)
    if not any(
        reference == "bilt" or reference.startswith("bilt.")
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for _, reference, _ in import_entries(node)
    ):
        return ()
    visitor = AxisAccessReview(source, tree)
    visitor.visit(tree)
    return tuple(visitor.notes)
