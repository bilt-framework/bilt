"""Internal rule-driven framework for source-only Python API migrations."""

import ast
import difflib
import sys
import typing
from dataclasses import dataclass

from bilt._tooling._errors import BiltCheckConfigurationError
from bilt._tooling.source.edit import SourceEditor
from bilt._tooling.source.index import ProjectIndex, ProjectVisitor
from bilt._tooling.source.project import source_files, validate_target

if typing.TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from bilt._tooling.migrate.cleanup import CleanupOptions
    from bilt._tooling.source.edit import SourceNode
    from bilt._tooling.source.project import SourceSelection


@dataclass(frozen=True, slots=True)
class Migration:
    source: str
    notes: tuple[str, ...]


type MigrationNode = ast.expr | ast.ImportFrom
type MigrationRule = Callable[[MigrationNode, MigrationContext], None]


class MigrationContext(ProjectVisitor):
    """Compose source edits for registered rules using lexical analysis."""

    def __init__(
        self,
        source: str,
        tree: ast.Module,
        rules: tuple[MigrationRule, ...],
        *,
        path: Path | None = None,
        project: ProjectIndex | None = None,
    ) -> None:
        package = project.package(path) if project is not None else ""
        exports = project.exports if project is not None else {}
        super().__init__(source, tree, package, exports)
        self.rules = rules
        self.parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
        self.path = path
        self.notes: list[str] = []
        self.review_notes: list[str] = []
        self.editor = SourceEditor(source, self.notes)
        self.imports: dict[tuple[str, str], str] = {}

    @typing.override
    def visit(self, node: ast.AST) -> None:
        super().visit(node)
        if isinstance(node, (ast.expr, ast.ImportFrom)):
            for rule in self.rules:
                rule(node, self)

    def note(self, node: SourceNode, message: str) -> None:
        """Record a source-located manual review item."""
        self.notes.append(f"{node.lineno}: {message}")

    @typing.override
    def unresolved_scope(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self.notes.append(f"{node.lineno}: review unresolved lexical scope manually")

    def ensure_import(self, module: str, member: str) -> bytes:
        """Return a usable imported reference, reserving a fresh alias if necessary."""
        for name, kind in self.scope.bindings.items():
            if self.scope.allowed is not None and name not in self.scope.allowed:
                continue
            if kind == f"{module}.{member}":
                return name.encode()
            if kind == module:
                return f"{name}.{member}".encode()
        key = (module, member)
        if key not in self.imports:
            name = member
            while name in self.names:
                name = "_" + name
            self.names.add(name)
            self.imports[key] = name
        return self.imports[key].encode()

    def finish(self) -> str:
        self.editor.insert_imports(self.tree, self.imports)
        return self.editor.finish()


def migrate_source(  # noqa: PLR0913 - independent source, rules, cleanup and analysis context.
    source: str,
    rules: tuple[MigrationRule, ...],
    *,
    cleanup: CleanupOptions | None = None,
    path: Path | None = None,
    review: Callable[[str, str], tuple[str, ...]] | None = None,
    project: ProjectIndex | None = None,
) -> Migration:
    """Rewrite a source string without importing or executing the model."""
    tree = ast.parse(source)
    visitor = MigrationContext(source, tree, rules, path=path, project=project)
    visitor.visit(tree)
    migrated = visitor.finish()
    if cleanup is not None and not visitor.notes:
        migrated = cleanup.apply(source, migrated, path=path)
    visitor.notes.extend(visitor.review_notes)
    if review is not None:
        visitor.notes.extend(review(source, migrated))
    return Migration(migrated, tuple(dict.fromkeys(visitor.notes)))


def migrate(  # noqa: PLR0913 - independent selection, rewrite and review policies.
    target: Path,
    rules: tuple[MigrationRule, ...],
    *,
    write: bool,
    selection: SourceSelection | None = None,
    cleanup: CleanupOptions | None = None,
    review: Callable[[str, str], tuple[str, ...]] | None = None,
) -> int:
    """Preview or apply source edits. Return 1 if manual review remains."""
    try:
        target = validate_target(target, selection.root if selection is not None else None)
    except BiltCheckConfigurationError as error:
        sys.stderr.write(f"{error}\n")
        return 2
    root = selection.root.resolve() if selection is not None else (target if target.is_dir() else target.parent)
    excludes = selection.excludes if selection is not None else ()
    targets = source_files(target, root, excludes)
    project = ProjectIndex.load(root, targets, excludes)
    changed = 0
    unresolved = 0
    for path in targets:
        try:
            original = project.sources.get(path)
            source = original.source if original is not None else path.read_bytes().decode("utf-8")
            result = migrate_source(source, rules, cleanup=cleanup, path=path, review=review, project=project)
            if source != result.source:
                changed += 1
                if write:
                    path.write_bytes(result.source.encode())
                else:
                    sys.stdout.writelines(
                        difflib.unified_diff(
                            source.splitlines(keepends=True),
                            result.source.splitlines(keepends=True),
                            fromfile=str(path),
                            tofile=str(path),
                        )
                    )
            for note in result.notes:
                sys.stderr.write(f"{path}:{note}\n")
            unresolved += len(result.notes)
        except (OSError, UnicodeError, SyntaxError, ValueError) as error:
            sys.stderr.write(f"{path}: {error}\n")
            unresolved += 1
    action = "Updated" if write else "Would update"
    sys.stdout.write(f"{action} {changed} file(s); {unresolved} manual review item(s).\n")
    return int(bool(unresolved))
