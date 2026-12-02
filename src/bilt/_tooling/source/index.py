"""Project-wide source bindings shared by Bilt checking and migration."""

import ast
import typing
from collections import Counter
from contextlib import suppress
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter

from bilt._tooling.source.lexical import InferredKind, SystemValue, import_entries
from bilt._tooling.source.objects import ObjectVisitor
from bilt._tooling.source.project import source_files

if typing.TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from bilt._tooling.source.lexical import Binding


@dataclass(frozen=True, slots=True)
class SourceFile:
    path: str
    source: str
    tree: ast.Module
    module: str = ""
    import_root: Path | None = None

    @property
    def package(self) -> str:
        return self.module if self.path.endswith("/__init__.py") else self.module.rpartition(".")[0]


def module_location(file: Path, root: Path) -> tuple[str, Path] | None:
    parts = file.relative_to(root).parts
    source_index = next((index for index in reversed(range(len(parts) - 1)) if parts[index] == "src"), None)
    if source_index is not None:
        import_root = root.joinpath(*parts[: source_index + 1])
        module_parts = list(parts[source_index + 1 :])
    else:
        import_root = root
        module_parts = list(parts)
    if module_parts[-1] == "__init__.py":
        module_parts.pop()
    else:
        module_parts[-1] = file.stem
    if not module_parts or not all(part.isidentifier() for part in module_parts):
        return None
    return ".".join(module_parts), import_root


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


class ProjectVisitor(ObjectVisitor):
    """Resolve project exports without executing or diagnosing consumer code."""

    def __init__(self, source: str, tree: ast.Module, package: str, exports: dict[str, Binding]) -> None:
        super().__init__(source, tree, package=package)
        self.exports = exports

    @typing.override
    def canonical_reference(self, reference: str) -> Binding:
        return resolve_export(reference, self.exports)

    @typing.override
    def bind_import(self, node: ast.Import | ast.ImportFrom, name: str, reference: str, path: str) -> None:
        if name != "*":
            self.scope.bindings[name] = resolve_export(reference, self.exports)

    @typing.override
    def function_binding(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> Binding:
        for decorator in node.decorator_list:
            kind = self.resolve(decorator)
            if kind is not None and kind in {"bilt.equation", "bilt.transform"}:
                return InferredKind(kind)
        return super().function_binding(node)


def _dependencies(source: SourceFile, modules: set[str]) -> set[str]:
    dependencies: set[str] = set()
    for node in ast.walk(source.tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for _, _, imported_path in import_entries(node, source.package):
                path = imported_path
                while path:
                    if path in modules:
                        dependencies.add(path)
                    path = path.rpartition(".")[0]
    return dependencies - {source.module}


def _module_exports(source: SourceFile, exports: dict[str, Binding]) -> dict[str, Binding]:
    try:
        visitor = ProjectVisitor(source.source, source.tree, source.package, exports)
    except SyntaxError:
        return {}  # Report invalid lexical scopes in the diagnostic pass.
    visitor.visit(source.tree)
    return {
        f"{source.module}.{name}": SystemValue(kind.system) if isinstance(kind, SystemValue) else kind
        for name, kind in visitor.scope.bindings.items()
    }


def build_exports(sources: list[SourceFile]) -> dict[str, Binding]:
    """Inspect dependencies before consumers; bound work on circular imports."""
    counts = Counter(source.module for source in sources if source.module)
    by_module = {source.module: source for source in sources if counts[source.module] == 1}
    modules = set(by_module)
    order = TopologicalSorter({name: sorted(_dependencies(source, modules)) for name, source in by_module.items()})
    # get_ready still exposes the acyclic portion if a cycle is present.
    with suppress(CycleError):
        order.prepare()
    exports: dict[str, Binding] = {}
    remaining = modules.copy()
    while order.is_active():
        ready = sorted(order.get_ready())
        for name in ready:
            exports.update(_module_exports(by_module[name], exports))
            remaining.remove(name)
        order.done(*ready)
    if not remaining:
        return exports
    # Circular components (and their consumers) get bounded synchronous passes.
    # Resolve aliases with cycle detection, and do not retain stale evidence.
    fixed = exports.copy()
    for _ in range(len(remaining) + 1):
        updated = fixed.copy()
        for name in sorted(remaining):
            updated.update(_module_exports(by_module[name], exports))
        if updated == exports:
            return exports
        exports = updated
    # Do not use unstable evidence from a component that failed to converge.
    return fixed


@dataclass(frozen=True, slots=True)
class ProjectIndex:
    """Original project sources and their resolved exports for a single invocation."""

    sources: dict[Path, SourceFile]
    exports: dict[str, Binding]

    @classmethod
    def load(cls, root: Path, targets: Sequence[Path], excludes: tuple[str, ...]) -> ProjectIndex:
        """Read project dependencies and explicitly selected targets without executing them."""
        sources: dict[Path, SourceFile] = {}
        for path in sorted(set(source_files(root, root, excludes)) | set(targets)):
            try:
                source = path.read_bytes().decode("utf-8")
                tree = ast.parse(source, filename=str(path))
            except OSError, UnicodeError, SyntaxError:
                # Selected invalid files are reported by the migration itself.
                continue
            module, import_root = module_location(path, root) or ("", None)
            sources[path] = SourceFile(path.relative_to(root).as_posix(), source, tree, module, import_root)
        return cls(sources, build_exports(list(sources.values())))

    def package(self, path: Path | None) -> str:
        """Return the package context of a selected source."""
        return self.sources[path].package if path is not None and path in self.sources else ""
