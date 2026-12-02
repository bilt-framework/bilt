"""Review shape-sensitive boundaries without guessing the intended model behaviour."""

import ast
import typing

from bilt._tooling.source.lexical import LexicalVisitor
from bilt._tooling.source.obsolete_api import QUANTITY_TENSOR, QUANTITY_TYPES

if typing.TYPE_CHECKING:
    from collections.abc import Iterator

    from bilt._tooling.migrate.engine import MigrationContext, MigrationNode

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


def _explicit_float_return(node: ast.Attribute, context: MigrationContext) -> bool:
    """An immediate return with an explicit builtin scalar result contract."""
    parent = context.parents.get(node)
    if not isinstance(parent, ast.Return):
        return False
    while (parent := context.parents.get(parent)) is not None:
        if isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef)):
            annotation = parent.returns
            return (isinstance(annotation, ast.Name) and annotation.id == "float") or (
                isinstance(annotation, ast.Constant) and annotation.value == "float"
            )
        if isinstance(parent, (ast.Lambda, ast.ClassDef)):
            return False
    return False


def _guarded_scalar_broadcast(node: ast.Attribute, context: MigrationContext) -> bool:
    """Only narrow the first positional argument of an already selected scalar branch."""
    call = context.parents.get(node)
    if not (
        isinstance(call, ast.Call)
        and call.args
        and call.args[0] is node
        and context.resolve(call.func) == "numpy.broadcast_to"
    ):
        return False
    statement = context.parents.get(call)
    if not isinstance(statement, ast.Return):
        return False
    branch = context.parents.get(statement)
    receiver = _quantity_receiver(node)
    return (
        isinstance(receiver, ast.Name)
        and isinstance(branch, ast.If)
        and branch.body[0] is statement
        and isinstance(branch.test, ast.UnaryOp)
        and isinstance(branch.test.op, ast.Not)
        and _checks_receiver(branch.test.operand, receiver, context, frozenset({QUANTITY_TENSOR}))
        and context.object_kind(receiver) in QUANTITY_TYPES
    )


def _immediate_quantity_assertion(node: ast.Attribute, context: MigrationContext) -> bool:
    """Recognise a direct name asserted immediately before a scalar return."""
    receiver = _quantity_receiver(node)
    statement = context.parents.get(node)
    if not isinstance(receiver, ast.Name) or not isinstance(statement, ast.Return):
        return False
    parent = context.parents.get(statement)
    if parent is None:
        return False
    for _, suite in ast.iter_fields(parent):
        if not isinstance(suite, list) or statement not in suite:
            continue
        index = suite.index(statement)
        if index and isinstance(previous := suite[index - 1], ast.Assert):
            return _checks_receiver(previous.test, receiver, context, QUANTITY_TYPES)
    return False


def migrate_scalar_boundary(node: MigrationNode, context: MigrationContext) -> None:
    """Use the existing scalar conversion contract, never reshape a tensor."""
    if not isinstance(node, ast.Attribute) or node.attr != "value" or not context.builtin_visible("float"):
        return
    receiver = _quantity_receiver(node)
    if not (
        _guarded_scalar_broadcast(node, context)
        or (
            _explicit_float_return(node, context)
            and (context.object_kind(receiver) in QUANTITY_TYPES or _immediate_quantity_assertion(node, context))
        )
    ):
        return
    context.editor.replace_expression(node, b"float(" + context.editor.render(node) + b")")


def review_quantity_shapes(source: str) -> tuple[str, ...]:
    """Report syntactically identifiable shape-sensitive sites in migrated source."""
    tree = ast.parse(source)
    visitor = QuantityShapeReview(source, tree)
    visitor.visit(tree)
    return tuple(visitor.notes)
