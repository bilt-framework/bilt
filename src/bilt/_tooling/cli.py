"""Bilt command-line interface."""

import argparse
import sys
from pathlib import Path

from bilt._tooling._errors import BiltCheckConfigurationError
from bilt._tooling.check import check_modules
from bilt._tooling.check.discovery import discover
from bilt._tooling.migrate.rules import migrate
from bilt._tooling.source.project import SourceProject


def main(argv: list[str] | None = None) -> int:
    """Run a Bilt CLI command, returning its exit code."""
    parser = argparse.ArgumentParser(prog="bilt")
    commands = parser.add_subparsers(dest="command", required=True)
    checker = commands.add_parser("check", help="Check Bilt model definitions")
    checker.add_argument("path", nargs="?", type=Path, default=Path(), help="File or directory to check")
    checker.add_argument("--config", type=Path, help="Alternative pyproject.toml")
    checker.add_argument("--module", action="append", dest="modules", help="Module/package to check (repeatable)")
    migration = commands.add_parser("migrate", help="Preview migration to the Bilt 0.5 API")
    migration.add_argument("path", nargs="?", type=Path, default=Path(), help="Python file or directory")
    migration.add_argument("--config", type=Path, help="Alternative pyproject.toml")
    migration.add_argument("--write", action="store_true", help="Apply safe changes to source files")
    migration.add_argument("--format", action="store_true", help="Format changed files with installed Ruff")
    args = parser.parse_args(argv)

    if args.command == "check":
        return _check(args.path, args.config, args.modules)
    if args.command == "migrate":
        return _migrate_project(args.path, args.config, write=args.write, format_source=args.format)
    return 2


def _settings(settings: dict[str, object], modules_override: list[str] | None) -> tuple[list[str], bool]:
    modules = modules_override if modules_override is not None else settings.get("modules", [])
    recursive = settings.get("recursive", True)
    if not isinstance(modules, list) or not all(isinstance(name, str) and name.strip() for name in modules):
        msg = "'modules' must be an array of nonempty module names"
        raise BiltCheckConfigurationError(msg)
    if not isinstance(recursive, bool):
        msg = "'recursive' must be true or false"
        raise BiltCheckConfigurationError(msg)
    return modules, recursive


def _migrate_project(target: Path, config: Path | None, *, write: bool, format_source: bool) -> int:
    try:
        project = SourceProject.load(target, config)
        selection = project.selection()
    except BiltCheckConfigurationError as error:
        sys.stderr.write(f"{error}\n")
        return 2
    return migrate(target, write=write, format_source=format_source, selection=selection)


def _check(target: Path, config: Path | None, modules_override: list[str] | None) -> int:
    try:
        project = SourceProject.load(target, config)
        selection = project.selection()
    except BiltCheckConfigurationError as error:
        sys.stderr.write(f"{error}\n")
        return 2
    try:
        modules, recursive = _settings(project.settings, modules_override)
        found = discover(target, selection.root, selection.excludes)
    except BiltCheckConfigurationError as error:
        sys.stderr.write(f"{project.config_path}: error: {error}\n")
        return 2

    all_modules = list(dict.fromkeys((*found.modules, *modules)))
    result = check_modules(
        all_modules,
        recursive=recursive,
        recursive_roots=modules,
        project_root=selection.root,
        import_paths=found.import_paths,
    )
    for problem in (*found.errors, *found.warnings):
        sys.stderr.write(f"{problem}\n")
    for diagnostic in result.diagnostics:
        sys.stderr.write(f"{diagnostic.location}: error: {diagnostic.code} {diagnostic.message}\n")
    for skipped in result.skipped:
        sys.stderr.write(
            f"{skipped.location}: note: skipped {skipped.definition} (depends on invalid {skipped.dependency!r})\n"
        )

    sys.stdout.write(
        f"Checked {result.modules} module(s): {result.systems} system(s), "
        f"{result.implementations} implementation(s), {result.equations} equation(s), "
        f"{result.transforms} transform(s).\n"
    )
    if result.skipped:
        sys.stderr.write(f"{len(result.skipped)} definition(s) skipped.\n")
    if result.diagnostics:
        sys.stderr.write(f"{len(result.diagnostics)} errors found.\n")
    if found.errors or result.diagnostics:
        return 1
    if not result.models:
        sys.stderr.write("error: no Bilt model definitions found in the selected sources\n")
        return 1
    sys.stdout.write("No definition errors found.\n")
    return 0
