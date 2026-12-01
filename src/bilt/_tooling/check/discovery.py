"""Find importable Bilt model definitions without importing unrelated Python files."""

import ast
import typing
from contextlib import suppress
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter

from bilt._tooling.check.api import ApiChecker, scan_api
from bilt._tooling.source.lexical import import_entries
from bilt._tooling.source.models import DECORATORS, IMPLEMENTATIONS, bilt_imports, recognised
from bilt._tooling.source.project import source_files, validate_target

if typing.TYPE_CHECKING:
    import collections.abc
    from pathlib import Path

    from bilt._tooling.source.lexical import Binding


@dataclass(frozen=True, slots=True)
class Discovery:
    """Candidate modules, import roots and source files that could not be inspected."""

    modules: tuple[str, ...]
    import_paths: tuple[Path, ...]
    errors: tuple[str, ...]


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


def _candidate(tree: ast.Module) -> bool:
    """Recognise Bilt model declarations by their direct imports."""
    decorators, implementations, modules = bilt_imports(ast.walk(tree))
    names = decorators | implementations
    members = DECORATORS | IMPLEMENTATIONS
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)) and any(
            recognised(decorator, names, modules, members=members) for decorator in node.decorator_list
        ):
            return True
        if isinstance(node, ast.Call) and recognised(node.func, names, modules, members=members):
            return True
    return False


def _module(file: Path, root: Path) -> tuple[str, Path] | None:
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
        checker = ApiChecker(source.source, source.tree, source.path, source.package, exports)
    except SyntaxError:
        return {}  # Report invalid lexical scopes in the diagnostic pass.
    checker.visit(source.tree)
    return {f"{source.module}.{name}": kind for name, kind in checker.scope.bindings.items()}


def _exports(sources: list[SourceFile]) -> dict[str, Binding]:
    """Inspect dependencies before consumers; bound work on circular imports."""
    by_module = {source.module: source for source in sources if source.module}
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


def _api_errors(sources: list[SourceFile]) -> list[str]:
    errors: list[str] = []
    exports = _exports(sources)
    for source in sources:
        try:
            checker = scan_api(source.source, source.tree, source.path, source.package, exports)
        except SyntaxError as error:
            line = f":{error.lineno}" if error.lineno else ""
            errors.append(f"{source.path}{line}: error: SyntaxError: {error.msg}")
            continue
        errors.extend(f"{item.location}: error: {item.code} {item.message}" for item in checker.diagnostics)
    return errors


def discover(target: Path, root: Path, excludes: collections.abc.Sequence[str]) -> Discovery:
    """Scan source safely; only candidate modules will later be imported by the checker."""
    root = root.resolve()
    target = validate_target(target, root)

    modules: set[str] = set()
    import_paths: set[Path] = {root, root / "src"}
    errors: list[str] = []
    sources: list[SourceFile] = []
    for file in source_files(target, root, excludes):
        relative = file.relative_to(root).as_posix()
        try:
            source = file.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(file))
        except (OSError, UnicodeError, SyntaxError) as error:
            line = f":{error.lineno}" if isinstance(error, SyntaxError) and error.lineno else ""
            errors.append(f"{relative}{line}: error: {type(error).__name__}: {error}")
            continue
        located = _module(file, root)
        module, import_root = located if located is not None else ("", None)
        item = SourceFile(relative, source, tree, module, import_root)
        sources.append(item)
        if not _candidate(tree):
            continue
        if item.import_root is None:
            errors.append(f"{relative}: error: cannot import this Bilt module; use an importable Python module name")
            continue
        modules.add(item.module)
        import_paths.add(item.import_root)
    errors.extend(_api_errors(sources))
    return Discovery(tuple(sorted(modules)), tuple(sorted(import_paths)), tuple(errors))
