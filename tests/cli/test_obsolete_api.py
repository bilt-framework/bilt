"""Test shared rename recognition and migration without changing the public API."""

import ast
import typing

import pytest

from bilt._tooling.check.api import ApiChecker
from bilt._tooling.migrate.engine import migrate_source
from bilt._tooling.migrate.renames import RenameApiRule
from bilt._tooling.source.obsolete_api import ApiRenames

if typing.TYPE_CHECKING:
    from pathlib import Path

_RENAMES = ApiRenames(
    symbols={"bilt.Dim": "Axis", "bilt.dim": "axis"},
    members={("bilt.Domain", "dims"): "axes"},
    keywords={("bilt.Domain", "dims"): "axes", ("bilt.Tensor.sum", "dim"): "axis"},
)
_RULES = (RenameApiRule(_RENAMES),)


def _diagnostics(source: str) -> list[str]:
    checker = ApiChecker(source, ast.parse(source), "model.py", "", {})
    checker.renames = _RENAMES
    checker.visit(checker.tree)
    return [item.message for item in checker.diagnostics if item.code == "BILT107"]


def test_shared_rename_recognition_and_edits() -> None:
    source = (
        "from bilt import (Dim as Alias, dim)  # keep\n"
        "import bilt as bt\n"
        "from bilt import Domain\n"
        "value: Alias = dim('time')\n"
        "other: bt.Dim = bt.dim('route')\n"
        "result = Domain(dims=(value,)).dims\n"
        "def read(value: Domain):\n"
        "    return value.dims\n"
    )
    expected = (
        "from bilt import (Axis as Alias, axis)  # keep\n"
        "import bilt as bt\n"
        "from bilt import Domain\n"
        "value: Alias = axis('time')\n"
        "other: bt.Axis = bt.axis('route')\n"
        "result = Domain(axes=(value,)).axes\n"
        "def read(value: Domain):\n"
        "    return value.axes\n"
    )
    assert _diagnostics(source) == [
        "Obsolete API name 'Dim'; use 'Axis' instead.",
        "Obsolete API name 'dim'; use 'axis' instead.",
        "Obsolete API name 'Dim'; use 'Axis' instead.",
        "Obsolete API name 'dim'; use 'axis' instead.",
        "Obsolete API name 'dims'; use 'axes' instead.",
        "Obsolete API name 'dims'; use 'axes' instead.",
        "Obsolete API name 'dims'; use 'axes' instead.",
    ]
    result = migrate_source(source, _RULES)
    assert result.source == expected
    assert not result.notes
    assert not _diagnostics(result.source)
    assert migrate_source(result.source, _RULES) == result


def test_constructor_assignments_properties_and_methods() -> None:
    source = (
        "from bilt import Domain, tensor, Tensor\n"
        "d = Domain(dims=(time,))\n"
        "a = d.dims\n"
        "t = tensor(values, over=time)\n"
        "b = t.domain.dims\n"
        "c = t.sum(dim=time)\n"
        "def read(t: Tensor):\n"
        "    return t.domain.dims, t.sum(dim=time)\n"
        "def local():\n"
        "    d = Domain(dims=(time,))\n"
        "    return d.dims\n"
    )
    expected = source.replace("dims", "axes").replace("dim=time", "axis=time")
    result = migrate_source(source, _RULES)
    assert result.source == expected
    assert not result.notes
    assert _diagnostics(source) == [
        "Obsolete API name 'dims'; use 'axes' instead.",
        "Obsolete API name 'dims'; use 'axes' instead.",
        "Obsolete API name 'dims'; use 'axes' instead.",
        "Obsolete API name 'dim'; use 'axis' instead.",
        "Obsolete API name 'dims'; use 'axes' instead.",
        "Obsolete API name 'dim'; use 'axis' instead.",
        "Obsolete API name 'dims'; use 'axes' instead.",
        "Obsolete API name 'dims'; use 'axes' instead.",
    ]
    assert not _diagnostics(result.source)


@pytest.mark.parametrize(
    "source",
    (
        "import bilt as bt\ndef shadow(bt):\n    return bt.dim('time')\n",
        "from bilt import Domain\ndef f(d: Domain | Unknown):\n    return d.dims\n",
        "from bilt import Domain\ndef f(d: Domain | int):\n    return d.dims\n",
        "from bilt import Domain\nfrom typing import Union\ndef f(d: Union[Domain, Unknown]):\n    return d.dims\n",
        "from bilt import Domain\nd = Domain()\nd = other\na = d.dims\n",
        "from unrelated import Domain\na = Domain(dims=()).dims\n",
        "import bilt as bt\na = [bt.dim('time') for bt in values]\n",
    ),
)
def test_unrelated_or_ambiguous_usage_is_preserved(source: str) -> None:
    assert not _diagnostics(source)
    result = migrate_source(source, _RULES)
    assert result.source == source
    assert not result.notes


def test_keyword_conflict_requires_manual_review() -> None:
    source = "from bilt import Domain\na = Domain(dims=(), axes=())\nb = Domain(dims=(), **kwargs)\n"
    assert _diagnostics(source) == [
        "Obsolete API name 'dims'; use 'axes' instead.",
        "Obsolete API name 'dims'; use 'axes' instead.",
    ]
    result = migrate_source(source, _RULES)
    assert result.source == source
    assert result.notes == (
        "2: review conflicting or unpacked keywords manually",
        "3: review conflicting or unpacked keywords manually",
    )


@pytest.mark.parametrize(
    "suffix",
    (
        "axis = other\na = dim('time')\n",
        "def f(dim):\n    return dim('time')\n",
        "__all__ = ['dim']\na = dim('time')\n",
        "a = globals()['dim']('time')\n",
        "value: 'dim'\n",
    ),
)
def test_import_fallback_preserves_bindings(suffix: str) -> None:
    result = migrate_source("from bilt import dim\n" + suffix, _RULES)
    assert result.source == "from bilt import axis as dim\n" + suffix
    assert not result.notes


def test_clean_import_in_function_and_package_reexport(tmp_path: Path) -> None:
    source = "from bilt import dim\ndef f():\n    return dim('time')\n"
    assert migrate_source(source, _RULES).source == source.replace("dim", "axis")
    result = migrate_source(source, _RULES, path=tmp_path / "__init__.py")
    assert result.source == source.replace("import dim", "import axis as dim")


def test_identifier_edits_preserve_utf8_comments_and_newlines() -> None:
    source = "import bilt as bt\r\nlabel = 'é'; value = bt.Domain(dims = ()).dims  # keep\r\n"
    result = migrate_source(source, _RULES)
    assert result.source == "import bilt as bt\r\nlabel = 'é'; value = bt.Domain(axes = ()).axes  # keep\r\n"
    assert not result.notes
