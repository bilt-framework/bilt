"""Shared project source selection for Bilt command-line tools."""

import os
import tomllib
import typing
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

from bilt._tooling._errors import BiltCheckConfigurationError

if typing.TYPE_CHECKING:
    import collections.abc

_IGNORED_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        ".tox",
        ".nox",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "__pycache__",
        "build",
        "dist",
        "node_modules",
        "site-packages",
        "tests",
        "benchmarks",
        "scripts",
    }
)


@dataclass(frozen=True, slots=True)
class SourceSelection:
    root: Path
    excludes: tuple[str, ...] = ()


def _check_table(data: dict[str, object]) -> dict[str, object]:
    settings: object = data
    for section in ("tool", "bilt", "check"):
        if not isinstance(settings, dict):
            msg = "[tool.bilt.check] must be a table"
            raise BiltCheckConfigurationError(msg)
        settings = settings.get(section, {})
    if not isinstance(settings, dict):
        msg = "[tool.bilt.check] must be a table"
        raise BiltCheckConfigurationError(msg)

    return settings


def _read_config(path: Path, *, required: bool) -> dict[str, object]:
    """Read optional project settings, reporting configuration failures consistently."""
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        if required:
            msg = "pyproject.toml not found"
            raise BiltCheckConfigurationError(msg) from None
        return {}
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise BiltCheckConfigurationError(str(error)) from error


@dataclass(frozen=True, slots=True)
class SourceProject:
    """Configuration shared by source-oriented CLI commands."""

    root: Path
    config_path: Path
    settings: dict[str, object]

    @classmethod
    def load(cls, target: Path, config: Path | None) -> SourceProject:
        root = project_root(target.absolute(), config)
        path = config.resolve() if config is not None else root / "pyproject.toml"
        try:
            settings = _check_table(_read_config(path, required=config is not None))
        except BiltCheckConfigurationError as error:
            msg = f"{path}: error: {error}"
            raise BiltCheckConfigurationError(msg) from error
        return cls(root, path, settings)

    def selection(self) -> SourceSelection:
        excludes = self.settings.get("exclude", [])
        if not isinstance(excludes, list) or not all(isinstance(item, str) and item.strip() for item in excludes):
            msg = f"{self.config_path}: error: 'exclude' must be an array of nonempty glob patterns"
            raise BiltCheckConfigurationError(msg)
        return SourceSelection(self.root, tuple(excludes))


def validate_target(target: Path, root: Path | None = None) -> Path:
    """Reject invalid or symlinked explicit targets before selecting files."""
    if target.is_symlink():
        msg = f"{target} must not be a symlink"
        raise BiltCheckConfigurationError(msg)
    target = target.resolve()
    if not target.is_dir() and not (target.is_file() and target.suffix == ".py"):
        msg = f"{target} must be an existing Python file or directory"
        raise BiltCheckConfigurationError(msg)
    if root is not None and not target.is_relative_to(root.resolve()):
        msg = f"{target} must be inside {root}"
        raise BiltCheckConfigurationError(msg)
    return target


def project_root(target: Path, config: Path | None) -> Path:
    """Choose the project containing a target, preferring an explicit pyproject.toml."""
    if config is not None:
        return config.resolve().parent
    start = target if target.is_dir() else target.parent
    for parent in (start, *start.parents):
        if (parent / "pyproject.toml").is_file():
            return parent
    if start.is_dir() and (start / "__init__.py").is_file():
        return start.parent
    return start


def _excluded(relative: Path, patterns: collections.abc.Sequence[str]) -> bool:
    path = relative.as_posix()
    return any(fnmatchcase(path, pattern) or fnmatchcase(path, pattern.rstrip("/") + "/*") for pattern in patterns)


def source_files(target: Path, root: Path, excludes: collections.abc.Sequence[str]) -> list[Path]:
    """Select Python sources without following symlinks or excluded directories."""
    if target.is_file():
        return [target] if not target.is_symlink() else []
    paths: list[Path] = []
    for parent, directories, filenames in os.walk(target):
        here = Path(parent)
        relative = here.relative_to(root)
        directories[:] = sorted(
            directory
            for directory in directories
            if directory not in _IGNORED_DIRS
            and not directory.startswith(".")
            and not (here / directory).is_symlink()
            and not _excluded(relative / directory, excludes)
        )
        for filename in sorted(filenames):
            file = here / filename
            if file.suffix == ".py" and not file.is_symlink() and not _excluded(file.relative_to(root), excludes):
                paths.append(file)
    return paths
