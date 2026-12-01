"""Characterise shared source analysis before refactoring check and migrate."""

import ast
from typing import TYPE_CHECKING

import pytest

from bilt._tooling.check.api import scan_api
from bilt._tooling.check.discovery import discover
from bilt._tooling.cli import main
from bilt._tooling.migrate.rules import migrate_source

if TYPE_CHECKING:
    from pathlib import Path


def _codes(source: str) -> list[str]:
    return [item.code for item in scan_api(source, ast.parse(source), "model.py", "", {}).diagnostics]


@pytest.mark.parametrize(
    "source",
    (
        pytest.param(
            "if use_custom:\n    from other import Quantity\nelse:\n    from bilt import Quantity\nx = Quantity(2, meter)\n",
            id="conditional-bilt-last",
        ),
        pytest.param(
            "if use_custom:\n    from bilt import Quantity\nelse:\n    from other import Quantity\nx = Quantity(2, meter)\n",
            id="conditional-other-last",
        ),
        pytest.param(
            "from other import Quantity\nif use_bilt:\n    from bilt import Quantity\nx = Quantity(2, meter)\n",
            id="conditional-rebinding",
        ),
        pytest.param(
            "from other import Quantity\nif use_bilt:\n    from bilt import Quantity\nelse:\n    Quantity = other\nx = Quantity(2, meter)\n",
            id="conditional-assignment",
        ),
        pytest.param(
            "def run():\n    if use_bilt:\n        from bilt import Quantity\n    return Quantity(2, meter)\n",
            id="function-conditional-import",
        ),
    ),
)
def test_ambiguous_constructor_bindings_are_not_assumed(source: str) -> None:
    # Both commands should require evidence that the reference really denotes Bilt.
    codes = _codes(source)
    migrated = migrate_source(source)
    assert (codes, migrated.source) == ([], source)


@pytest.mark.parametrize(
    "source",
    (
        pytest.param(
            "from other import Q\nfor item in items:\n    from bilt import Quantity as Q\nx = Q(2, meter)\n",
            id="for-zero-iterations",
        ),
        pytest.param(
            "from bilt import Quantity as Q\nfor item in items:\n    x = Q(2, meter)\n    Q = other\n",
            id="for-later-iteration",
        ),
        pytest.param(
            "from bilt import Quantity as Q\nwhile Q(2, meter):\n    Q = other\n",
            id="while-repeated-condition",
        ),
        pytest.param(
            "from other import Q\nwhile flag:\n    from bilt import Quantity as Q\n    break\nx = Q(2, meter)\n",
            id="while-conditional-import",
        ),
        pytest.param(
            "from other import Q\nfor item in items:\n    break\nelse:\n    from bilt import Quantity as Q\nx = Q(2, meter)\n",
            id="for-else-break",
        ),
        pytest.param(
            "from bilt import Quantity as Q\ntry:\n    Q = other\nexcept Error:\n    x = Q(2, meter)\n",
            id="exception-before-assignment",
        ),
        pytest.param(
            "from other import Q\ntry:\n    risky()\nexcept Error:\n    from bilt import Quantity as Q\nx = Q(2, meter)\n",
            id="exception-only-import",
        ),
        pytest.param(
            "from other import Q\ntry:\n    risky()\nexcept First:\n    from bilt import Quantity as Q\nexcept Second:\n    x = Q(2, meter)\n",
            id="mutually-exclusive-handlers",
        ),
        pytest.param(
            "from bilt import Quantity as Q\ntry:\n    risky()\nexcept Error as Q:\n    x = Q(2, meter)\n",
            id="exception-target",
        ),
        pytest.param(
            "from other import Q\ntry:\n    risky()\n    from bilt import Quantity as Q\nfinally:\n    x = Q(2, meter)\n",
            id="finally-partial-try",
        ),
        pytest.param(
            "from other import Q\ntry:\n    risky()\nexcept* Error:\n    from bilt import Quantity as Q\nx = Q(2, meter)\n",
            id="exception-group",
        ),
        pytest.param(
            "from bilt import Quantity as Q\nasync def run():\n    async for Q in items:\n        pass\n    return Q(2, meter)\n",
            id="async-for-target",
        ),
    ),
)
def test_ambiguous_control_flow_bindings_are_not_assumed(source: str) -> None:
    assert (_codes(source), migrate_source(source).source) == ([], source)


@pytest.mark.parametrize(
    "source",
    (
        "from bilt import Quantity as Q\nfor item in items:\n    x = Q(2, meter)\n",
        "from bilt import Quantity as Q\nwhile flag:\n    x = Q(2, meter)\n",
        "from bilt import Quantity as Q\ntry:\n    risky()\nexcept Error:\n    x = Q(2, meter)\n",
        "from bilt import Quantity as Q\ntry:\n    risky()\nfinally:\n    x = Q(2, meter)\n",
        "from bilt import Quantity as Q\nfor Q in Q(2, meter):\n    pass\n",
        "for item in items:\n    from bilt import Quantity as Q\n    x = Q(2, meter)\n",
        "try:\n    risky()\nexcept Error:\n    from bilt import Quantity as Q\n    x = Q(2, meter)\n",
    ),
)
def test_unambiguous_control_flow_references_are_migrated(source: str) -> None:
    assert _codes(source) == ["BILT106"]
    migrated = migrate_source(source)
    assert "2 * meter" in migrated.source
    assert not _codes(migrated.source)
    assert migrate_source(migrated.source) == migrated


def test_identical_conditional_bindings_are_preserved() -> None:
    source = "if flag:\n    from bilt import Quantity\nelse:\n    from bilt import Quantity\nx = Quantity(2, meter)\n"
    assert _codes(source) == ["BILT106"]
    assert not _codes(migrate_source(source).source)


def test_nested_constructor_check_and_migration_agree() -> None:
    source = "from bilt import Quantity, Tensor\nx = Tensor([Quantity(2, meter).value], domain)\n"
    assert _codes(source) == ["BILT106", "BILT106"]

    migrated = migrate_source(source)

    assert not _codes(migrated.source)
    assert not migrated.notes
    assert migrate_source(migrated.source) == migrated


@pytest.mark.parametrize(
    "depth",
    (
        pytest.param(1, id="single-reexport"),
        pytest.param(12, id="long-reexport-chain"),
    ),
)
def test_api_check_follows_reexport_chain(tmp_path: Path, depth: int) -> None:
    # File names force discovery to encounter the consumer before its dependencies.
    (tmp_path / "a_consumer.py").write_text("from alias_00 import model\nmodel.evaluate()\n", encoding="utf-8")
    for index in range(depth):
        target = f"alias_{index + 1:02}" if index + 1 < depth else "z_model"
        (tmp_path / f"alias_{index:02}.py").write_text(f"from {target} import model\n", encoding="utf-8")
    (tmp_path / "z_model.py").write_text(
        "from bilt import Implementation\nmodel = Implementation(None, [])\n", encoding="utf-8"
    )

    found = discover(tmp_path, tmp_path, ())

    assert len(found.errors) == 1
    assert found.errors[0].startswith("a_consumer.py:2:1: error: BILT104 ")


def test_api_check_leaves_circular_reexports_unresolved(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("from b import model\nmodel.evaluate()\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("from a import model\n", encoding="utf-8")

    assert not discover(tmp_path, tmp_path, ()).errors


def test_api_check_recognises_reexported_obsolete_constructor(tmp_path: Path) -> None:
    # The checker has enough project-level evidence to diagnose this reference.
    # Whether a future migration should rewrite across re-exports is a separate policy decision.
    (tmp_path / "a_consumer.py").write_text("from z_compat import Quantity\nx = Quantity(2, meter)\n", encoding="utf-8")
    (tmp_path / "z_compat.py").write_text("from bilt import Quantity\n", encoding="utf-8")

    found = discover(tmp_path, tmp_path, ())

    assert len(found.errors) == 1
    assert found.errors[0].startswith("a_consumer.py:2:5: error: BILT106 ")


@pytest.mark.parametrize(
    ("source", "expected"),
    (
        ("from bilt import Quantity\nvalue: Quantity\nvalue(2, meter)\n", []),
        ("from bilt import Quantity\nvalue = Quantity(2, meter)\nvalue(2, meter)\n", ["BILT106"]),
        ("from bilt import tensor\nvalue = tensor(2)\nalias = value\nalias.scalar(2)\n", []),
        ("from bilt import Tensor\ndef run(value: Tensor):\n    alias = value\n    alias.scalar(2)\n", []),
    ),
)
def test_inferred_instances_are_not_constructor_references(source: str, expected: list[str]) -> None:
    assert _codes(source) == expected
    assert not _codes(migrate_source(source).source)


def test_reexported_instance_is_not_constructor_reference(tmp_path: Path) -> None:
    (tmp_path / "a_consumer.py").write_text(
        "from z_model import value\nvalue.scalar(2)\nvalue._values\n", encoding="utf-8"
    )
    (tmp_path / "z_model.py").write_text("from bilt import tensor\nvalue = tensor(2)\n", encoding="utf-8")

    found = discover(tmp_path, tmp_path, ())

    assert len(found.errors) == 1
    assert found.errors[0].startswith("a_consumer.py:3:1: error: BILT102 ")


def test_factory_inference_follows_relative_reexports(tmp_path: Path) -> None:
    package = tmp_path / "models"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "a_consumer.py").write_text("from .b_model import model\nmodel.evaluate()\n", encoding="utf-8")
    (package / "b_model.py").write_text("from .c_factory import factory\nmodel = factory(None, [])\n", encoding="utf-8")
    (package / "c_factory.py").write_text("from .z_api import Implementation as factory\n", encoding="utf-8")
    (package / "z_api.py").write_text("from bilt import Implementation\n", encoding="utf-8")
    found = discover(tmp_path, tmp_path, ())
    assert len(found.errors) == 1
    assert found.errors[0].startswith("models/a_consumer.py:2:1: error: BILT104 ")


def test_migrate_ignores_checker_only_configuration(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[tool.bilt.check]\nmodules = 3\nrecursive = "invalid"\nexclude = ["skip.py"]\n', encoding="utf-8"
    )
    source = "from bilt import Quantity\nx = Quantity(2, meter)\n"
    selected = tmp_path / "model.py"
    skipped = tmp_path / "skip.py"
    selected.write_text(source, encoding="utf-8")
    skipped.write_text(source, encoding="utf-8")
    assert main(["migrate", str(tmp_path), "--write"]) == 0
    assert selected.read_text(encoding="utf-8") == "x = 2 * meter\n"
    assert skipped.read_text(encoding="utf-8") == source
    invalid_configuration = 2
    assert main(["check", str(tmp_path)]) == invalid_configuration


def test_package_module_alias_remains_resolvable(tmp_path: Path) -> None:
    package = tmp_path / "models"
    package.mkdir()
    (package / "__init__.py").write_text("from . import model\n", encoding="utf-8")
    (package / "model.py").write_text(
        "from bilt import Implementation\nvalue = Implementation(None, [])\n", encoding="utf-8"
    )
    (tmp_path / "consumer.py").write_text("from models import model\nmodel.value.evaluate()\n", encoding="utf-8")
    found = discover(tmp_path, tmp_path, ())
    assert len(found.errors) == 1
    assert found.errors[0].startswith("consumer.py:2:1: error: BILT104 ")


@pytest.mark.parametrize(
    ("guard_import", "guard"),
    (
        ("from typing import TYPE_CHECKING", "TYPE_CHECKING"),
        ("from typing import TYPE_CHECKING as TC", "TC"),
        ("import typing as t", "t.TYPE_CHECKING"),
    ),
)
def test_type_only_quantity_union_in_function_annotation(guard_import: str, guard: str) -> None:
    source = (
        f"{guard_import}\nif {guard}:\n    from bilt import Quantity, QuantityTensor\n"
        "def run(value: Quantity | QuantityTensor) -> QuantityTensor | Quantity:\n    return value\n"
    )
    migrated = migrate_source(source)
    assert migrated.source == (
        f"{guard_import}\nif {guard}:\n    from bilt import Quantity\n"
        "def run(value: Quantity) -> Quantity:\n    return value\n"
    )
    assert not migrated.notes
    assert migrate_source(migrated.source) == migrated


def test_type_only_quantity_union_in_class_annotation() -> None:
    source = (
        "from typing import TYPE_CHECKING\nfrom bilt import Quantity\n"
        "if TYPE_CHECKING:\n    from bilt import QuantityTensor, Tensor\n"
        "class Data:\n    value: Quantity | QuantityTensor\n    date: Tensor\n"
    )
    migrated = migrate_source(source)
    assert "    value: Quantity\n" in migrated.source
    assert "    from bilt import Tensor\n" in migrated.source
    assert not migrated.notes


def test_qualified_type_only_quantity_union() -> None:
    source = (
        "import typing\nif typing.TYPE_CHECKING:\n    import bilt as b\n"
        "def run() -> b.Quantity | b.QuantityTensor:\n    return value\n"
    )
    assert "def run() -> b.Quantity:" in migrate_source(source).source


def test_type_only_imports_do_not_supply_runtime_evidence() -> None:
    source = (
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from bilt import Quantity, QuantityTensor\n"
        "x = Quantity(2, meter)\nalias = Quantity | QuantityTensor\n"
        "def run(value: Quantity | QuantityTensor = Quantity(2, meter)):\n    return Quantity(3, meter)\n"
    )
    migrated = migrate_source(source)
    assert migrated.source == source.replace("value: Quantity | QuantityTensor", "value: Quantity")
    assert not _codes(source)
    assert not _codes(migrated.source)


@pytest.mark.parametrize(
    "source",
    (
        "if TYPE_CHECKING:\n    from bilt import Quantity, QuantityTensor\nx: Quantity | QuantityTensor\n",
        (
            "from typing import TYPE_CHECKING\nTYPE_CHECKING = flag\n"
            "if TYPE_CHECKING:\n    from bilt import Quantity, QuantityTensor\nx: Quantity | QuantityTensor\n"
        ),
        (
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n"
            "    from bilt import Quantity, QuantityTensor\nelse:\n    from other import Quantity, QuantityTensor\n"
            "x: Quantity | QuantityTensor\n"
        ),
        (
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from bilt import Quantity, QuantityTensor\n"
            "from other import QuantityTensor\nx: Quantity | QuantityTensor\n"
        ),
        (
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from bilt import Quantity, QuantityTensor\n"
            "class Data:\n    QuantityTensor = other\n    x: Quantity | QuantityTensor\n"
        ),
        (
            "from typing import TYPE_CHECKING\nx: Quantity | QuantityTensor\n"
            "if TYPE_CHECKING:\n    from bilt import Quantity, QuantityTensor\n"
        ),
        (
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from bilt import Quantity, QuantityTensor\n"
            "x: Annotated[object, Quantity | QuantityTensor]\n"
        ),
    ),
)
def test_ambiguous_or_non_type_only_union_is_not_rewritten(source: str) -> None:
    assert migrate_source(source).source == source
