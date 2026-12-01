"""Check consumer source for confidently identifiable uses of Bilt internals."""

import ast
import typing
from collections import Counter

from bilt._tooling.source.lexical import InferredKind, LexicalVisitor
from bilt._tooling.source.obsolete_api import QUANTITY_KINDS, TENSOR, constructor_message, obsolete_constructor
from bilt.core._validation import Diagnostic

if typing.TYPE_CHECKING:
    import symtable

    from bilt._tooling.source.lexical import Binding

_OBJECTS = frozenset(
    {
        "bilt.Implementation",
        "bilt.Number",
        "bilt.Quantity",
        "bilt.units.Quantity",
        "bilt.QuantityTensor",
        "bilt.Tensor",
        "bilt.PYTHON_BACKEND",
        "bilt.JAX_BACKEND",
        "bilt.equation",
        "bilt.transform",
        "bilt.tensor",
    }
)
_IMPLEMENTATION_METHODS = frozenset({"evaluate", "get_evaluation", "analyser_for", "structural_analysis"})
_BACKEND_METHODS = frozenset({"transpile", "chain_case", "apply_alignment", "transpile_linear_solve"})
_BACKENDS = frozenset({"bilt.PYTHON_BACKEND", "bilt.JAX_BACKEND"})
_ATTRIBUTE_ARGUMENTS = 2


def _private_path(path: str) -> bool:
    return path.startswith("bilt.") and (
        path == "bilt.core"
        or path.startswith("bilt.core.")
        or any(part.startswith("_") for part in path.split(".")[1:])
    )


def _stable_module_values(tree: ast.Module) -> set[str]:
    candidates: set[str] = set()
    for statement in tree.body:
        if isinstance(statement, ast.Assign):
            candidates.update(target.id for target in statement.targets if isinstance(target, ast.Name))
        elif isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
            candidates.add(statement.target.id)
        elif isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            candidates.add(statement.name)
    writes: Counter[str] = Counter()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            writes[node.id] += 1
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            writes[node.name] += 1
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            writes.update(alias.asname or alias.name.partition(".")[0] for alias in node.names)
        elif isinstance(node, ast.Global):
            writes.update(node.names)
    return {name for name in candidates if writes[name] == 1}


def resolve_export(reference: str, exports: dict[str, Binding]) -> Binding:
    """Follow explicit project aliases without treating cycles as evidence."""
    seen: set[str] = set()
    while reference in exports:
        if reference in seen:
            return None
        seen.add(reference)
        binding = exports[reference]
        if not isinstance(binding, str) or binding == reference:
            return binding
        reference = binding
    return reference


class ApiChecker(LexicalVisitor):
    """Track explicit imports, straightforward assignments and annotations within scopes."""

    def __init__(self, source: str, tree: ast.Module, path: str, package: str, exports: dict[str, Binding]) -> None:
        super().__init__(source, tree, package=package)
        self.path = path
        self.exports = exports
        self.module_bindings = self.scope.bindings
        self.stable_values = _stable_module_values(tree)
        self.diagnostics: list[Diagnostic] = []

    def _report(self, node: ast.expr | ast.stmt, code: str, message: str) -> None:
        self.diagnostics.append(Diagnostic(f"{self.path}:{node.lineno}:{node.col_offset + 1}", message, code))

    @typing.override
    def binding(self, node: ast.expr | None) -> Binding:
        """Keep inferred kinds distinct from actual references."""
        reference = super().binding(node)
        if isinstance(reference, str):
            return resolve_export(reference, self.exports)
        if reference is not None:
            return reference
        if isinstance(node, ast.Name) and node.id not in self.scope.bindings:
            return self._parameter_binding(node.id)
        if isinstance(node, ast.Call):
            kind = self.resolve(node.func)
            if kind is not None and kind in _OBJECTS:
                return InferredKind(TENSOR if kind == "bilt.tensor" else kind)
        return None

    def _parameter_binding(self, name: str) -> InferredKind | None:
        members = self.scope.parameter_members.get(name, set())
        if len(members) == 1:
            return InferredKind(next(iter(members)))
        return InferredKind("bilt.Quantity") if members and members <= QUANTITY_KINDS else None

    @typing.override
    def annotation_binding(self, node: ast.expr | None) -> InferredKind | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            try:
                return self.annotation_binding(ast.parse(node.value, mode="eval").body)
            except SyntaxError:
                return None
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            left = self.annotation_binding(node.left)
            right = self.annotation_binding(node.right)
            if left is not None and right is not None and {left.name, right.name} <= QUANTITY_KINDS:
                return InferredKind("bilt.Quantity")
        if (
            isinstance(node, ast.Subscript)
            and self.resolve(node.value) == "typing.Annotated"
            and isinstance(node.slice, ast.Tuple)
            and node.slice.elts
        ):
            return self.annotation_binding(node.slice.elts[0])
        kind = self.resolve(node)
        return InferredKind(kind) if kind is not None and kind in _OBJECTS else None

    @typing.override
    def union_members(self, node: ast.expr | None) -> set[str]:
        members = super().union_members(node)
        if not members and (kind := self.annotation_binding(node)) is not None:
            return {kind.name}
        return members

    def _object_kind(self, node: ast.expr) -> str | None:
        binding = self.binding(node)
        return binding.name if isinstance(binding, InferredKind) else binding

    @typing.override
    def bind_import(self, node: ast.Import | ast.ImportFrom, name: str, reference: str, path: str) -> None:
        if _private_path(path):
            self._report(node, "BILT101", f"Private Bilt import {path!r}; use a documented public import instead.")
        if name != "*":
            self.scope.bindings[name] = resolve_export(reference, self.exports)

    def _member(self, node: ast.expr, parent: str | None, name: str) -> None:
        if name.startswith("__bilt_"):
            self._report(node, "BILT103", f"Reserved Bilt metadata {name!r}; use declared system fields instead.")
        elif parent == "bilt.Implementation" and name in _IMPLEMENTATION_METHODS:
            self._report(
                node,
                "BILT104",
                f"Internal Implementation.{name}; activate the implementation and request a declared system field.",
            )
        elif parent in _BACKENDS and name in _BACKEND_METHODS:
            self._report(
                node, "BILT105", f"Internal backend method {name!r}; select a backend with its context manager."
            )
        elif parent in _OBJECTS and name.startswith("_") and not name.startswith("__"):
            self._report(node, "BILT102", f"Private Bilt attribute {name!r}; use the documented public API.")
        elif (
            parent is not None
            and parent not in _OBJECTS
            and not _private_path(parent)
            and _private_path(f"{parent}.{name}")
        ):
            self._report(node, "BILT101", f"Private Bilt namespace or attribute {name!r}; use a public import instead.")

    @typing.override
    def visit_Attribute(self, node: ast.Attribute) -> None:
        self._member(node, self._object_kind(node.value), node.attr)
        self.generic_visit(node)

    @typing.override
    def visit_Call(self, node: ast.Call) -> None:
        if (
            self.is_builtin_call(node, "getattr", "setattr", "delattr", "hasattr")
            and len(node.args) >= _ATTRIBUTE_ARGUMENTS
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ):
            self._member(node, self._object_kind(node.args[0]), node.args[1].value)
        self.generic_visit(node)
        if (kind := obsolete_constructor(node, self)) is not None:
            self._report(node, "BILT106", constructor_message(kind))

    @typing.override
    def function_binding(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> InferredKind | None:
        for decorator in node.decorator_list:
            kind = self.resolve(decorator)
            if kind is not None and kind in {"bilt.equation", "bilt.transform"}:
                return InferredKind(kind)
        return None

    @typing.override
    def function_bindings(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda, table: symtable.SymbolTable
    ) -> dict[str, Binding]:
        bindings = super().function_bindings(node, table)
        bindings.update(
            {
                name: self.module_bindings[name]
                for name in self.stable_values.intersection(self.module_bindings)
                if name not in table.get_identifiers() or table.lookup(name).is_global()
            }
        )
        return bindings

    @typing.override
    def local_names(self, node: ast.FunctionDef | ast.AsyncFunctionDef, table: symtable.SymbolTable) -> set[str]:
        return super().local_names(node, table) | {
            name
            for name in table.get_identifiers()
            if table.lookup(name).is_local()
            and table.lookup(name).is_assigned()
            and not table.lookup(name).is_imported()
        }


def scan_api(source: str, tree: ast.Module, path: str, package: str, exports: dict[str, Binding]) -> ApiChecker:
    checker = ApiChecker(source, tree, path, package, exports)
    checker.visit(tree)
    return checker
