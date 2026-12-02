"""Find importable Bilt model definitions without importing unrelated Python files."""

import ast
import typing
from dataclasses import dataclass

from bilt._tooling.check.api import scan_api
from bilt._tooling.source.index import ProjectIndex, SourceFile, module_location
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
    warnings: tuple[str, ...] = ()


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


def _api_findings(sources: list[SourceFile], exports: dict[str, Binding]) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    for source in sources:
        try:
            checker = scan_api(source.source, source.tree, source.path, source.package, exports)
        except SyntaxError as error:
            line = f":{error.lineno}" if error.lineno else ""
            errors.append(f"{source.path}{line}: error: SyntaxError: {error.msg}")
            continue
        errors.extend(f"{item.location}: error: {item.code} {item.message}" for item in checker.diagnostics)
        warnings.extend(f"{item.location}: warning: {item.code} {item.message}" for item in checker.warnings)
    return errors, warnings


def discover(target: Path, root: Path, excludes: collections.abc.Sequence[str]) -> Discovery:
    """Scan source safely; only candidate modules will later be imported by the checker."""
    root = root.resolve()
    target = validate_target(target, root)

    modules: set[str] = set()
    import_paths: set[Path] = {root, root / "src"}
    errors: list[str] = []
    sources: list[SourceFile] = []
    targets = source_files(target, root, excludes)
    project = ProjectIndex.load(root, targets, tuple(excludes))
    for file in targets:
        item = project.sources.get(file)
        if item is None:
            try:
                source = file.read_bytes().decode("utf-8")
                tree = ast.parse(source, filename=str(file))
            except (OSError, UnicodeError, SyntaxError) as error:
                line = f":{error.lineno}" if isinstance(error, SyntaxError) and error.lineno else ""
                errors.append(f"{file.relative_to(root).as_posix()}{line}: error: {type(error).__name__}: {error}")
                continue
            module, import_root = module_location(file, root) or ("", None)
            item = SourceFile(file.relative_to(root).as_posix(), source, tree, module, import_root)
        sources.append(item)
        if not _candidate(item.tree):
            continue
        if item.import_root is None:
            errors.append(f"{item.path}: error: cannot import this Bilt module; use an importable Python module name")
            continue
        modules.add(item.module)
        import_paths.add(item.import_root)
    api_errors, warnings = _api_findings(sources, project.exports)
    errors.extend(api_errors)
    return Discovery(tuple(sorted(modules)), tuple(sorted(import_paths)), tuple(errors), tuple(warnings))
