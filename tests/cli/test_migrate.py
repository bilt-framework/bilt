"""Source-only migration regression tests."""

import typing

from bilt._tooling.cli import main
from bilt._tooling.migrate.rules import migrate_source

if typing.TYPE_CHECKING:
    from pathlib import Path

    import pytest


def test_quantity_constructor_and_union() -> None:
    source = "from bilt import Quantity as Q, QuantityTensor as QT\nMass = Q | QT\nx = Q(2.0, meter)\n"
    result = migrate_source(source)
    assert "Mass = Q\n" in result.source
    assert "QuantityTensor as QT" not in result.source
    assert "x = 2.0 * meter" in result.source
    assert not result.notes
    assert migrate_source(result.source).source == result.source


def test_module_alias_tensor_scalar() -> None:
    source = "import bilt as b\nx = b.Tensor.scalar(2, unit=meter)\n"
    assert "x = b.tensor(2, unit=meter)" in migrate_source(source).source


def test_unrelated_shadowed_constructor() -> None:
    source = "from bilt import Quantity as Q\nQ = other\nx = Q(2, meter)\n"
    assert migrate_source(source).source == source


def test_manual_review_preserves_comments() -> None:
    source = "from bilt import Quantity\nx = Quantity(\n    2,  # keep this\n    meter,\n)\n"
    result = migrate_source(source)
    assert result.source == source
    assert result.notes


def test_utf8_offsets_and_line_endings() -> None:
    source = "from bilt import Quantity\r\nname = 'é'; x = Quantity(2, meter)\r\n"
    assert migrate_source(source).source == "name = 'é'; x = 2 * meter\r\n"


def test_cli_preview_and_write(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "model.py"
    original = "from bilt import Quantity\nx = Quantity(2, meter)\n"
    path.write_text(original, encoding="utf-8")
    assert main(["migrate", str(path)]) == 0
    assert path.read_text(encoding="utf-8") == original
    assert "Would update 1 file(s)" in capsys.readouterr().out
    assert main(["migrate", str(path), "--write"]) == 0
    assert path.read_text(encoding="utf-8") == "x = 2 * meter\n"
    assert main(["migrate", str(path), "--write"]) == 0
    assert "Updated 0 file(s)" in capsys.readouterr().out


def test_keyword_quantity_and_evaluation_order() -> None:
    source = "from bilt import Quantity\nx = Quantity(value=2, unit=meter)\ny = Quantity(unit=u(), value=v())\n"
    result = migrate_source(source)
    assert "x = 2 * meter" in result.source
    assert "y = Quantity(unit=u(), value=v())" in result.source
    assert len(result.notes) == 1


def test_direct_tensor_constructors_insert_import() -> None:
    source = "from bilt import Tensor, QuantityTensor\nx = Tensor(v, d)\ny = QuantityTensor(v, d, u)\n"
    result = migrate_source(source)
    assert result.source.startswith("from bilt import tensor\n")
    assert "from bilt import Tensor" not in result.source
    assert "x = tensor(values=v, domain=d)" in result.source
    assert "y = tensor(values=v, domain=d, unit=u)" in result.source
    assert not result.notes
    assert migrate_source(result.source).source == result.source


def test_tensor_factory_import_collision_and_future() -> None:
    source = '"""Docstring."""\nfrom __future__ import annotations\nfrom bilt import Tensor\ntensor = other\nx = Tensor.scalar(2, u)\n'
    result = migrate_source(source)
    assert "from __future__ import annotations\nfrom bilt import tensor as _tensor\n" in result.source
    assert "x = _tensor(2, unit=u)" in result.source
    assert not result.notes


def test_dimensioned_tensor_annotation() -> None:
    source = (
        "from typing import Annotated\nfrom bilt import Tensor\n"
        "from bilt.units.dimensions import MASS\n"
        "Mass = Annotated[Tensor, MASS]\nPlain = Annotated[Tensor, 'metadata']\n"
    )
    result = migrate_source(source)
    assert "from bilt import QuantityTensor\n" in result.source
    assert "Mass = Annotated[QuantityTensor, MASS]" in result.source
    assert "Plain = Annotated[Tensor, 'metadata']" in result.source
    assert migrate_source(result.source).source == result.source


def test_multiline_union() -> None:
    source = "from bilt import Quantity, QuantityTensor\nMass = (\n    Quantity |\n    QuantityTensor\n)\n"
    assert "Mass = (\n    Quantity\n)" in migrate_source(source).source


def test_migrate_functions_with_local_assignments() -> None:
    source = "from bilt import Quantity\ndef model(x):\n    value = x + 1\n    return Quantity(value, meter)\n"
    result = migrate_source(source)
    assert "return value * meter" in result.source
    assert not result.notes
    assert migrate_source(result.source).source == result.source


def test_lexically_shadowed_constructor_is_not_rewritten() -> None:
    source = (
        "from bilt import Quantity as Q\n"
        "def model():\n"
        "    x = Q(2, meter)\n"
        "    Q = other\n"
        "    return x\n"
        "def by_argument(Q):\n"
        "    return Q(2, meter)\n"
        "def by_branch(flag):\n"
        "    if flag:\n"
        "        Q = other\n"
        "    return Q(2, meter)\n"
    )
    assert migrate_source(source).source == source


def test_global_reassignment_is_not_rewritten() -> None:
    source = "from bilt import Quantity as Q\ndef model():\n    return Q(2, meter)\nQ = other\n"
    assert migrate_source(source).source == source


def test_nested_function_free_variable_is_not_rewritten() -> None:
    source = (
        "from bilt import Quantity as Q\n"
        "def outer(Q):\n"
        "    def inner():\n"
        "        return Q(2, meter)\n"
        "    return inner\n"
    )
    assert migrate_source(source).source == source


def test_method_does_not_inherit_class_constructor_binding() -> None:
    source = (
        "from bilt import Quantity as Q\n"
        "class Model:\n"
        "    Q = other\n"
        "    def run(self):\n"
        "        x = 2\n"
        "        return Q(x, meter)\n"
    )
    assert "return x * meter" in migrate_source(source).source


def test_unconditional_function_local_import() -> None:
    source = "def model():\n    from bilt import Quantity as Q\n    return Q(2, meter)\n"
    result = migrate_source(source)
    assert "return 2 * meter" in result.source
    assert not result.notes


def test_conditional_local_import_is_not_rewritten() -> None:
    source = "def model(flag):\n    if flag:\n        from bilt import Quantity as Q\n    return Q(2, meter)\n"
    assert migrate_source(source).source == source


def test_async_function_with_locals() -> None:
    source = "from bilt import Quantity\nasync def model():\n    x = 2\n    return Quantity(x, meter)\n"
    assert "return x * meter" in migrate_source(source).source


def test_explicit_global_write_is_not_rewritten() -> None:
    source = (
        "from bilt import Quantity as Q\n"
        "def change():\n"
        "    global Q\n"
        "    Q = other\n"
        "def model():\n"
        "    return Q(2, meter)\n"
    )
    assert migrate_source(source).source == source


def test_defaults_are_evaluated_in_enclosing_scope() -> None:
    source = "from bilt import Quantity as Q\ndef model(Q=Q(2, meter)):\n    return Q(2, meter)\n"
    result = migrate_source(source)
    assert "def model(Q=2 * meter):" in result.source
    assert "return Q(2, meter)" in result.source


def test_dictionary_comprehension_ingress() -> None:
    source = (
        "from bilt import Quantity\n"
        "def rollout(ambitions):\n"
        "    return Model(**{name: Quantity(value, percent) for name, value in ambitions.items()})\n"
    )
    result = migrate_source(source)
    assert "name: value * percent" in result.source
    assert not result.notes
    assert migrate_source(result.source).source == result.source


def test_comprehension_forms() -> None:
    source = (
        "from bilt import Quantity as Q\n"
        "a = [Q(x, u) for x in xs]\n"
        "b = {Q(x, u) for x in xs}\n"
        "c = (Q(x, u) for x in xs)\n"
    )
    result = migrate_source(source)
    assert "a = [x * u for x in xs]" in result.source
    assert "b = {x * u for x in xs}" in result.source
    assert "c = (x * u for x in xs)" in result.source
    assert not result.notes


def test_comprehension_shadowing_and_first_iterable() -> None:
    source = "from bilt import Quantity as Q\nx = [Q(2, u) for Q in Q(3, u)]\n"
    assert "[Q(2, u) for Q in 3 * u]" in migrate_source(source).source


def test_later_comprehension_target_shadows_earlier_filter() -> None:
    source = "from bilt import Quantity as Q\nx = [Q(v, u) for v in xs if Q(v, u) for Q in ys]\n"
    assert migrate_source(source).source == source


def test_lambda_global_and_shadowed_argument() -> None:
    source = "from bilt import Quantity as Q\na = lambda x: Q(x, u)\nb = lambda Q: Q(2, u)\n"
    result = migrate_source(source)
    assert "lambda x: x * u" in result.source
    assert "lambda Q: Q(2, u)" in result.source


def test_lambda_defaults_in_outer_scope() -> None:
    source = "from bilt import Quantity as Q\na = lambda Q=Q(2, u): Q(3, u)\n"
    assert "lambda Q=2 * u: Q(3, u)" in migrate_source(source).source


def test_multiline_quantity_constructor() -> None:
    source = "from bilt import Quantity\nx = Quantity(\n    value,\n    mega / gram,\n)\n"
    result = migrate_source(source)
    assert "x = value * (mega / gram)" in result.source
    assert not result.notes


def test_multiline_tensor_constructor() -> None:
    source = "import bilt as b\nx = b.QuantityTensor(\n    v,\n    d,\n    u,\n)\n"
    result = migrate_source(source)
    assert "x = b.tensor(values=v, domain=d, unit=u)" in result.source
    assert not result.notes


def test_nested_constructors_are_migrated_in_one_pass() -> None:
    source = "import bilt as b\nx = b.Tensor.scalar(b.Quantity(2, u))\n"
    result = migrate_source(source)
    assert "x = b.tensor(2 * u)" in result.source
    assert not result.notes
    assert migrate_source(result.source).source == result.source


def test_nested_edit_keeps_comments_in_outer_call() -> None:
    source = "import bilt as b\nx = b.Tensor.scalar(\n    b.Quantity(2, u),  # retain\n)\n"
    result = migrate_source(source)
    assert "b.Tensor.scalar(\n    2 * u,  # retain" in result.source
    assert result.notes


def test_class_comprehension_does_not_use_class_local_alias() -> None:
    source = "from bilt import Quantity as Q\nclass Model:\n    Q = other\n    x = [Q(v, u) for v in xs]\n"
    assert migrate_source(source).source == source


def test_mixed_tensor_parameter_runtime_check() -> None:
    source = (
        "from bilt import Quantity, Tensor, QuantityTensor\n"
        "def elapsed(date: float | Quantity | Tensor, origin: float | Quantity | Tensor):\n"
        "    date_dims = date.domain.dims if isinstance(date, Tensor) else ()\n"
        "    origin_dims = origin.domain.dims if isinstance(origin, Tensor) else ()\n"
        "    return date_dims, origin_dims\n"
    )
    result = migrate_source(source)
    assert "isinstance(date, (Tensor, QuantityTensor))" in result.source
    assert "isinstance(origin, (Tensor, QuantityTensor))" in result.source
    assert "date.domain.axes" in result.source
    assert "origin.domain.axes" in result.source
    assert not result.notes
    assert migrate_source(result.source) == result


def test_mixed_tensor_runtime_check_inserts_missing_import() -> None:
    source = "from bilt import Quantity, Tensor\ndef axes(x: Quantity | Tensor):\n    return isinstance(x, Tensor)\n"
    result = migrate_source(source)
    assert result.source.startswith("from bilt import QuantityTensor\n")
    assert "isinstance(x, (Tensor, QuantityTensor))" in result.source
    assert not result.notes


def test_unknown_or_unitless_tensor_checks_require_review() -> None:
    source = (
        "from bilt import Tensor\n"
        "def unitless(x: Tensor):\n"
        "    return isinstance(x, Tensor)\n"
        "def unknown(x):\n"
        "    return isinstance(x, Tensor)\n"
    )
    result = migrate_source(source)
    assert result.source == source
    assert result.notes == (
        "3: review Tensor runtime check for unit-bearing values",
        "5: review Tensor runtime check for unit-bearing values",
    )


def test_mixed_tensor_reassigned_parameter_requires_review() -> None:
    source = (
        "from bilt import Quantity, Tensor\n"
        "def axes(x: Quantity | Tensor):\n"
        "    x = other()\n"
        "    return isinstance(x, Tensor)\n"
    )
    result = migrate_source(source)
    assert result.source == source
    assert result.notes


def test_runtime_check_respects_shadowed_isinstance() -> None:
    source = (
        "from bilt import Quantity, Tensor\n"
        "def axes(x: Quantity | Tensor, isinstance):\n"
        "    return isinstance(x, Tensor)\n"
    )
    result = migrate_source(source)
    assert result.source == source
    assert not result.notes


def test_runtime_check_respects_shadowed_global_builtin() -> None:
    source = (
        "from bilt import Quantity, Tensor\n"
        "def axes(x: Quantity | Tensor):\n"
        "    return isinstance(x, Tensor)\n"
        "isinstance = other\n"
    )
    assert migrate_source(source).source == source


def test_runtime_check_does_not_infer_nested_container_types() -> None:
    source = (
        "from bilt import Quantity, Tensor\ndef axes(x: list[Quantity | Tensor]):\n    return isinstance(x, Tensor)\n"
    )
    result = migrate_source(source)
    assert result.source == source
    assert result.notes


def test_runtime_check_qualified_and_quoted_union() -> None:
    source = "import bilt as b\ndef axes(x: 'b.Quantity | b.Tensor'):\n    return isinstance(x, b.Tensor)\n"
    result = migrate_source(source)
    assert "isinstance(x, (b.Tensor, b.QuantityTensor))" in result.source
    assert not result.notes


def test_runtime_check_comprehension_shadowing() -> None:
    source = (
        "from bilt import Quantity, Tensor\n"
        "def axes(x: Quantity | Tensor):\n"
        "    return [isinstance(x, Tensor) for x in xs]\n"
    )
    result = migrate_source(source)
    assert result.source == source
    assert result.notes


def test_quantity_expression_precedence() -> None:
    source = "from bilt import Quantity\nx = a / Quantity(b + c, u / v)\ny = Quantity(a, u).value\n"
    result = migrate_source(source)
    assert result.source == "x = a / ((b + c) * (u / v))\ny = (a * u).value\n"
    assert not result.notes


def test_optional_ruff_format(tmp_path: Path) -> None:
    path = tmp_path / "model.py"
    path.write_text("from bilt import Quantity\nx=Quantity(2,meter)\n", encoding="utf-8")
    assert main(["migrate", str(path), "--write", "--format"]) == 0
    assert path.read_text(encoding="utf-8") == "x = 2 * meter\n"


def test_migration_respects_project_source_selection(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text('[tool.bilt.check]\nexclude = ["generated.py"]\n', encoding="utf-8")
    original = "from bilt import Quantity\nx = Quantity(2, meter)\n"
    model = tmp_path / "model.py"
    generated = tmp_path / "generated.py"
    tests = tmp_path / "tests"
    tests.mkdir()
    example = tests / "example.py"
    for path in (model, generated, example):
        path.write_text(original, encoding="utf-8")
    assert main(["check", str(tmp_path)]) == 1
    assert main(["migrate", str(tmp_path), "--write"]) == 0
    assert model.read_text(encoding="utf-8") == "x = 2 * meter\n"
    assert generated.read_text(encoding="utf-8") == original
    assert example.read_text(encoding="utf-8") == original
    assert main(["migrate", str(example), "--write"]) == 0
    assert example.read_text(encoding="utf-8") == "x = 2 * meter\n"


def test_combined_axis_and_quantity_migration() -> None:
    source = (
        "import bilt as b\n"
        "from bilt.units import meter\n"
        "time = b.dim('time')\n"
        "d = b.Domain(dims=(time,))\n"
        "q = b.QuantityTensor([1.0], b.Domain(dims=(time,)), meter)\n"
        "a = d.dims\n"
    )
    expected = (
        "import bilt as b\n"
        "from bilt.units import meter\n"
        "time = b.axis('time')\n"
        "d = b.Domain(axes=(time,))\n"
        "q = b.tensor(values=[1.0], domain=b.Domain(axes=(time,)), unit=meter)\n"
        "a = d.axes\n"
    )
    result = migrate_source(source)
    assert result.source == expected
    assert not result.notes
    assert migrate_source(result.source) == result


def test_cli_axis_preview_and_write(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "model.py"
    original = "from bilt import dim\ntime = dim('time')\n"
    path.write_text(original, encoding="utf-8")
    assert main(["migrate", str(path)]) == 0
    assert path.read_text(encoding="utf-8") == original
    assert "Would update 1 file(s)" in capsys.readouterr().out
    assert main(["migrate", str(path), "--write"]) == 0
    assert path.read_text(encoding="utf-8") == original.replace("dim", "axis")
    assert main(["migrate", str(path), "--write"]) == 0
    assert "Updated 0 file(s)" in capsys.readouterr().out


def test_unresolved_axis_chain_reports_manual_review() -> None:
    source = "from bilt import QuantityTensor\nresult = model.output\naxes = result.domain.dims\n"
    result = migrate_source(source)
    assert result.source == source
    assert result.notes == ("3: review unresolved .domain.dims access; use .axes for a Bilt domain",)


def test_unrelated_axis_chain_is_not_migrated() -> None:
    source = "from unrelated import result\naxes = result.domain.dims\n"
    result = migrate_source(source)
    assert result.source == source
    assert not result.notes


def test_fuels_model_output_and_import_migration() -> None:
    source = (
        "from bilt import QuantityTensor, dim, tensor\n"
        "scenario = dim('time')\n"
        "def check(model):\n"
        "    result = model.output\n"
        "    assert isinstance(result, QuantityTensor)\n"
        "    assert result.domain.dims == (scenario,)\n"
        "def read(model, name):\n"
        "    return getattr(model, name)\n"
    )
    expected = source.replace(
        "from bilt import QuantityTensor, dim, tensor",
        "from bilt import QuantityTensor, tensor\nfrom bilt import axis as dim",
    ).replace(".dims", ".axes")
    result = migrate_source(source)
    assert result.source == expected
    assert not result.notes
    assert migrate_source(result.source) == result


def test_project_migration_resolves_relative_helper_without_editing_dependency(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'demo'\nversion = '0.1.0'\n", encoding="utf-8")
    package = tmp_path / "src" / "demo"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    helper = package / "helpers.py"
    original = (
        "from bilt import QuantityTensor\n"
        "def load() -> QuantityTensor:\n"
        "    return other\n"
        "raise RuntimeError('analysis must not execute source')\n"
    )
    helper.write_text(original, encoding="utf-8")
    consumer = package / "consumer.py"
    source = "from .helpers import load as read\nresult = read()\naxes = result.domain.dims\n"
    consumer.write_text(source, encoding="utf-8")
    assert main(["migrate", str(consumer)]) == 0
    assert "+axes = result.domain.axes" in capsys.readouterr().out
    assert consumer.read_text(encoding="utf-8") == source
    assert main(["migrate", str(consumer), "--write"]) == 0
    assert consumer.read_text(encoding="utf-8") == source.replace(".dims", ".axes")
    assert helper.read_text(encoding="utf-8") == original
    assert main(["migrate", str(consumer), "--write"]) == 0
    assert "Updated 0 file(s)" in capsys.readouterr().out


def test_project_migration_resolves_src_import_from_explicit_tests_target(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'demo'\nversion = '0.1.0'\n", encoding="utf-8")
    package = tmp_path / "src" / "demo"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    helper = package / "helpers.py"
    helper.write_text(
        "from bilt import QuantityTensor\ndef load() -> QuantityTensor:\n    return other\n", encoding="utf-8"
    )
    tests = tmp_path / "tests"
    tests.mkdir()
    consumer = tests / "test_model.py"
    source = "from demo.helpers import load\naxes = load().domain.dims\n"
    consumer.write_text(source, encoding="utf-8")
    assert main(["migrate", str(tests), "--write"]) == 0
    assert consumer.read_text(encoding="utf-8") == source.replace(".dims", ".axes")


def test_project_migration_preserves_shadowed_and_unknown_helpers(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'demo'\nversion = '0.1.0'\n", encoding="utf-8")
    helper = tmp_path / "helpers.py"
    helper.write_text(
        "from bilt import QuantityTensor\ndef load() -> QuantityTensor:\n    return other\n", encoding="utf-8"
    )
    consumer = tmp_path / "consumer.py"
    source = (
        "from helpers import load\n"
        "from missing import unknown\n"
        "def read(load):\n"
        "    return load().domain.dims\n"
        "axes = unknown().domain.dims\n"
    )
    consumer.write_text(source, encoding="utf-8")
    assert main(["migrate", str(consumer), "--write"]) == 0
    assert consumer.read_text(encoding="utf-8") == source


def test_type_checking_cleanup_with_dynamic_runtime_getattr() -> None:
    source = (
        "from __future__ import annotations\n"
        "from typing import TYPE_CHECKING\n"
        "from bilt import Quantity\n"
        "if TYPE_CHECKING:\n"
        "    from bilt import QuantityTensor, Tensor\n"
        "def load(value: Tensor) -> Quantity | QuantityTensor:\n"
        "    return Quantity(2, meter)\n"
        "def read(model, name):\n"
        "    return getattr(model, name)\n"
    )
    expected = source.replace("QuantityTensor, Tensor", "Tensor")
    expected = expected.replace("Quantity | QuantityTensor", "Quantity").replace("Quantity(2, meter)", "2 * meter")
    result = migrate_source(source)
    assert result.source == expected
    assert not result.notes
    assert migrate_source(result.source) == result


def test_dynamic_namespace_access_still_blocks_type_only_removal() -> None:
    source = (
        "from __future__ import annotations\n"
        "from typing import TYPE_CHECKING\n"
        "from bilt import Quantity\n"
        "if TYPE_CHECKING:\n"
        "    from bilt import QuantityTensor\n"
        "def load() -> Quantity | QuantityTensor:\n"
        "    return Quantity(2, meter)\n"
        "namespace = globals()\n"
    )
    result = migrate_source(source)
    assert "from bilt import QuantityTensor" in result.source
    assert result.notes == ("5: review retained import bilt.QuantityTensor; cleanup could not safely remove it",)
    assert migrate_source(result.source) == result
