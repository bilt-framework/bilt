"""Check consumer source for confidently identifiable uses of Bilt internals."""

import ast
import typing

from bilt._tooling.source.index import ProjectVisitor
from bilt._tooling.source.objects import OBJECTS
from bilt._tooling.source.obsolete_api import (
    AXIS_RENAMES,
    constructor_message,
    legacy_tensor_runtime_check,
    obsolete_constructor,
)
from bilt.core._validation import Diagnostic

if typing.TYPE_CHECKING:
    from bilt._tooling.source.lexical import Binding
    from bilt._tooling.source.obsolete_api import ApiRenames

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


class ApiChecker(ProjectVisitor):
    """Track explicit imports, straightforward assignments and annotations within scopes."""

    def __init__(self, source: str, tree: ast.Module, path: str, package: str, exports: dict[str, Binding]) -> None:
        super().__init__(source, tree, package, exports)
        self.path = path
        self.renames: ApiRenames | None = AXIS_RENAMES
        self.diagnostics: list[Diagnostic] = []
        self.warnings: list[Diagnostic] = []

    def _report(self, node: ast.expr | ast.stmt | ast.alias | ast.keyword, code: str, message: str) -> None:
        self.diagnostics.append(Diagnostic(f"{self.path}:{node.lineno}:{node.col_offset + 1}", message, code))

    @typing.override
    def visit(self, node: ast.AST) -> None:
        super().visit(node)
        if self.renames is not None and isinstance(node, (ast.expr, ast.ImportFrom)):
            for match in self.renames.findings(node, self):
                if match.suspected:
                    location = f"{self.path}:{match.node.lineno}:{match.node.col_offset + 1}"
                    self.warnings.append(Diagnostic(location, match.message, match.code))
                else:
                    self._report(match.node, match.code, match.message)

    @typing.override
    def bind_import(self, node: ast.Import | ast.ImportFrom, name: str, reference: str, path: str) -> None:
        if _private_path(path):
            self._report(node, "BILT101", f"Private Bilt import {path!r}; use a documented public import instead.")
        super().bind_import(node, name, reference, path)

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
        elif parent in OBJECTS and name.startswith("_") and not name.startswith("__"):
            self._report(node, "BILT102", f"Private Bilt attribute {name!r}; use the documented public API.")
        elif (
            parent is not None
            and parent not in OBJECTS
            and not _private_path(parent)
            and _private_path(f"{parent}.{name}")
        ):
            self._report(node, "BILT101", f"Private Bilt namespace or attribute {name!r}; use a public import instead.")

    @typing.override
    def visit_Attribute(self, node: ast.Attribute) -> None:
        self._member(node, self.object_kind(node.value), node.attr)
        self.generic_visit(node)

    @typing.override
    def visit_Call(self, node: ast.Call) -> None:
        if (
            self.is_builtin_call(node, "getattr", "setattr", "delattr", "hasattr")
            and len(node.args) >= _ATTRIBUTE_ARGUMENTS
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ):
            self._member(node, self.object_kind(node.args[0]), node.args[1].value)
        self.generic_visit(node)
        if (kind := obsolete_constructor(node, self)) is not None:
            self._report(node, "BILT106", constructor_message(kind))
        if legacy_tensor_runtime_check(node, self):
            location = f"{self.path}:{node.lineno}:{node.col_offset + 1}"
            self.warnings.append(
                Diagnostic(
                    location,
                    "Mixed quantity/tensor parameter uses Tensor runtime check; review whether both tensor carriers are intended.",
                    "BILT109",
                )
            )


def scan_api(source: str, tree: ast.Module, path: str, package: str, exports: dict[str, Binding]) -> ApiChecker:
    checker = ApiChecker(source, tree, path, package, exports)
    checker.visit(tree)
    return checker
