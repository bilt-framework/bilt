"""Test shared recognition and migration of obsolete tensor axis names."""

import ast
import typing

import pytest

from bilt._tooling.check.api import ApiChecker
from bilt._tooling.check.discovery import discover
from bilt._tooling.migrate.engine import migrate_source
from bilt._tooling.migrate.renames import RenameApiRule
from bilt._tooling.migrate.rules import migrate
from bilt._tooling.source.obsolete_api import AXIS_RENAMES
from bilt._tooling.source.project import SourceSelection

if typing.TYPE_CHECKING:
    from pathlib import Path

_RULES = (RenameApiRule(AXIS_RENAMES),)


def _diagnostics(source: str) -> list[str]:
    checker = ApiChecker(source, ast.parse(source), "model.py", "", {})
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
    expected = source.replace("dims", "axes").replace("dim=time", "time")
    result = migrate_source(source, _RULES)
    assert result.source == expected
    assert not result.notes
    assert _diagnostics(source) == [
        "Obsolete API name 'dims'; use 'axes' instead.",
        "Obsolete API name 'dims'; use 'axes' instead.",
        "Obsolete API name 'dims'; use 'axes' instead.",
        "Obsolete API name 'dim'; pass the tensor arguments positionally.",
        "Obsolete API name 'dims'; use 'axes' instead.",
        "Obsolete API name 'dim'; pass the tensor arguments positionally.",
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


@pytest.mark.parametrize("method", ("sum", "mean", "min", "max", "prod", "isel", "sel"))
@pytest.mark.parametrize("carrier", ("Tensor", "QuantityTensor"))
def test_axis_method_keywords(method: str, carrier: str) -> None:
    extra = ", index=0" if method == "isel" else ", coordinate=0" if method == "sel" else ""
    source = f"from bilt import {carrier}\ndef f(t: {carrier}):\n    return t.{method}(dim=time{extra})\n"
    assert _diagnostics(source) == ["Obsolete API name 'dim'; pass the tensor arguments positionally."]
    result = migrate_source(source, _RULES)
    assert result.source == source.replace("dim=time", "time").replace("index=", "").replace("coordinate=", "")
    assert not result.notes
    assert not _diagnostics(result.source)


def test_coordinate_axis_renames() -> None:
    source = (
        "from bilt import CoordinateAxis, coordinate_axis\n"
        "c = CoordinateAxis(dimension=time, coordinates=(1, 2))\n"
        "d = coordinate_axis(dimension=time, coordinates=(1, 2))\n"
        "a = c.dimension, d.dimension\n"
    )
    expected = source.replace("dimension=", "axis=").replace(".dimension", ".axis")
    result = migrate_source(source, _RULES)
    assert result.source == expected
    assert not result.notes
    assert _diagnostics(source)
    assert not _diagnostics(expected)


def test_symbolic_exports() -> None:
    source = (
        "from bilt.symbolic import dim, coordinate_axis, domain\n"
        "time = dim('time')\n"
        "d = domain(time)\n"
        "c = coordinate_axis(dimension=time, coordinates=(1,))\n"
        "a = d.dims, c.dimension\n"
    )
    result = migrate_source(source, _RULES)
    assert result.source == source.replace("dim,", "axis,").replace("dim(", "axis(").replace(
        "dimension=", "axis="
    ).replace(".dims", ".axes").replace(".dimension", ".axis")
    assert not result.notes
    assert not _diagnostics(result.source)


def test_physical_dimensions_and_external_apis_unchanged() -> None:
    source = (
        "from bilt.units import Dimension\n"
        "from bilt.units.dimensions import LENGTH\n"
        "from bilt import Quantity\n"
        "import numpy as np\n"
        "def f(x: Quantity, external):\n"
        "    return x.unit.dimension, LENGTH, external.dims, external.sum(dim=0), np.sum(external, axis=0)\n"
    )
    assert not _diagnostics(source)
    assert migrate_source(source, _RULES).source == source


@pytest.mark.parametrize(
    "call",
    ("t.isel(index=next_index(), dim=next_axis())", "t.sum(dim=time, **kwargs)", "t.sum(time, dim=time)"),
)
def test_positional_argument_ambiguity_requires_review(call: str) -> None:
    source = f"from bilt import Tensor\ndef f(t: Tensor):\n    return {call}\n"
    result = migrate_source(source, _RULES)
    assert result.source == source
    assert result.notes == ("3: review positional tensor arguments manually",)
    assert _diagnostics(source) == ["Obsolete API name 'dim'; pass the tensor arguments positionally."]


def test_positional_arguments_preserve_parentheses_comments_and_order() -> None:
    source = (
        "from bilt import Tensor\n"
        "def f(t: Tensor):\n"
        "    return t.isel(dim = (next_axis()),  # keep\n"
        "                  index = next_index())\n"
    )
    result = migrate_source(source, _RULES)
    assert result.source == source.replace("dim = ", "").replace("index = ", "")
    assert not result.notes
    assert not _diagnostics(result.source)
    assert migrate_source(result.source, _RULES) == result


@pytest.mark.parametrize("guard", ("Tensor", "QuantityTensor", "(Tensor, QuantityTensor)"))
def test_guarded_tensor_domain_access(guard: str) -> None:
    source = (
        "from bilt import Tensor, QuantityTensor\n"
        "def f(t: float | Tensor | QuantityTensor):\n"
        f"    a = t.domain.dims if isinstance(t, {guard}) else t.domain.dims\n"
        f"    if isinstance(t, {guard}):\n"
        "        b = t.domain.dims\n"
        "    return t.domain.dims\n"
    )
    expected = source.replace("a = t.domain.dims", "a = t.domain.axes").replace(
        "b = t.domain.dims", "b = t.domain.axes"
    )
    result = migrate_source(source, _RULES)
    assert result.source == expected
    assert result.notes == (
        "3: review unresolved .domain.dims access; use .axes for a Bilt domain",
        "6: review unresolved .domain.dims access; use .axes for a Bilt domain",
    )
    assert _diagnostics(source) == [
        "Obsolete API name 'dims'; use 'axes' instead.",
        "Obsolete API name 'dims'; use 'axes' instead.",
    ]
    assert not _diagnostics(expected)


@pytest.mark.parametrize(
    "source",
    (
        "from bilt import Tensor\ndef f(t, isinstance):\n    return t.domain.dims if isinstance(t, Tensor) else ()\n",
        "from bilt import Tensor\ndef f(t):\n    if isinstance(t, Tensor):\n        t = other\n        return t.domain.dims\n",
        "from bilt import Tensor\ndef f(t):\n    return t.domain.dims if isinstance(t, (Tensor, Other)) else ()\n",
    ),
)
def test_ambiguous_guards_are_not_used_for_axis_migration(source: str) -> None:
    assert not _diagnostics(source)
    assert migrate_source(source, _RULES).source == source


@pytest.mark.parametrize("carrier", ("Tensor", "QuantityTensor"))
def test_assertion_narrows_model_outputs(carrier: str) -> None:
    source = (
        f"from bilt import {carrier}\n"
        "def read(model):\n"
        "    result = model.output\n"
        f"    assert isinstance(result, {carrier})\n"
        "    return result.domain.dims\n"
    )
    result = migrate_source(source, _RULES)
    assert result.source == source.replace(".dims", ".axes")
    assert not result.notes
    assert _diagnostics(source) == ["Obsolete API name 'dims'; use 'axes' instead."]
    assert not _diagnostics(result.source)


def test_assertion_narrowing_does_not_escape_branch_or_reassignment() -> None:
    source = (
        "from bilt import QuantityTensor\n"
        "def read(model, flag):\n"
        "    result = model.output\n"
        "    if flag:\n"
        "        assert isinstance(result, QuantityTensor)\n"
        "        a = result.domain.dims\n"
        "    b = result.domain.dims\n"
        "    assert isinstance(result, QuantityTensor)\n"
        "    c = result.domain.dims\n"
        "    result = other\n"
        "    return result.domain.dims\n"
    )
    expected = source.replace("a = result.domain.dims", "a = result.domain.axes").replace(
        "c = result.domain.dims", "c = result.domain.axes"
    )
    assert migrate_source(source, _RULES).source == expected
    assert _diagnostics(source) == [
        "Obsolete API name 'dims'; use 'axes' instead.",
        "Obsolete API name 'dims'; use 'axes' instead.",
    ]


def test_local_guard_and_reassignment() -> None:
    source = (
        "from bilt import QuantityTensor\n"
        "def read(model):\n"
        "    result = model.output\n"
        "    if isinstance(result, QuantityTensor):\n"
        "        a = result.domain.dims\n"
        "        result = other\n"
        "        b = result.domain.dims\n"
        "    return result.domain.dims\n"
    )
    assert migrate_source(source, _RULES).source == source.replace("a = result.domain.dims", "a = result.domain.axes")
    assert _diagnostics(source) == ["Obsolete API name 'dims'; use 'axes' instead."]


def test_dimension_docstring_does_not_block_import_rename() -> None:
    source = (
        '"""Calculate over a scenario dimension."""\n'
        "from bilt import QuantityTensor, dim, tensor\n"
        "scenario = dim('time')\n"
    )
    expected = source.replace("dim, tensor", "axis, tensor").replace("dim('time')", "axis('time')")
    assert migrate_source(source, _RULES).source == expected


def test_dynamic_access_retains_lint_compatible_alias() -> None:
    source = (
        "from bilt import QuantityTensor, dim, tensor\n"
        "scenario = dim('time')\n"
        "def read(model, name):\n"
        "    return getattr(model, name)\n"
    )
    expected = source.replace(
        "from bilt import QuantityTensor, dim, tensor",
        "from bilt import QuantityTensor, tensor\nfrom bilt import axis as dim",
    )
    result = migrate_source(source, _RULES)
    assert result.source == expected
    assert not result.notes
    assert not _diagnostics(result.source)
    assert migrate_source(result.source, _RULES) == result


@pytest.mark.parametrize("exit_statement", ("return ()", "raise ValueError"))
def test_negative_tensor_guard_narrows_continuation(exit_statement: str) -> None:
    source = (
        "from bilt import QuantityTensor\n"
        "def read(value):\n"
        "    if not isinstance(value, QuantityTensor):\n"
        f"        {exit_statement}\n"
        "    return tuple(str(d) for d in value.domain.dims)\n"
    )
    result = migrate_source(source, _RULES)
    assert result.source == source.replace(".dims", ".axes")
    assert not result.notes
    assert _diagnostics(source) == ["Obsolete API name 'dims'; use 'axes' instead."]
    assert not _diagnostics(result.source)


def test_negative_guard_without_exit_does_not_narrow() -> None:
    source = (
        "from bilt import QuantityTensor\n"
        "def read(value):\n"
        "    if not isinstance(value, QuantityTensor):\n"
        "        print(value)\n"
        "    return value.domain.dims\n"
    )
    assert migrate_source(source, _RULES).source == source
    assert not _diagnostics(source)


def test_multiline_retained_import_alias() -> None:
    source = (
        "from bilt import (\n"
        "    QuantityTensor,\n"
        "    dim,\n"
        "    tensor,\n"
        ")\n"
        "scenario = dim('time')\n"
        "def read(model, name):\n"
        "    return getattr(model, name)\n"
    )
    expected = source.replace("    dim,\n", "").replace(")\n", ")\nfrom bilt import (\n    axis as dim,\n)\n", 1)
    result = migrate_source(source, _RULES)
    assert result.source == expected
    assert not result.notes
    assert migrate_source(result.source, _RULES) == result


@pytest.mark.parametrize("annotation", ("QuantityTensor", "'QuantityTensor'", "Annotated[QuantityTensor, MASS]"))
def test_module_helper_return_annotation(annotation: str) -> None:
    source = (
        "from typing import Annotated\n"
        "from bilt import QuantityTensor\n"
        f"def load() -> {annotation}:\n"
        "    return model.output\n"
        "def read():\n"
        "    mass = load()\n"
        "    return mass.domain.dims, load().domain.dims\n"
    )
    result = migrate_source(source, _RULES)
    assert result.source == source.replace(".dims", ".axes")
    assert not result.notes
    assert _diagnostics(source) == [
        "Obsolete API name 'dims'; use 'axes' instead.",
        "Obsolete API name 'dims'; use 'axes' instead.",
    ]
    assert not _diagnostics(result.source)


@pytest.mark.parametrize(
    "definition",
    (
        "async def load() -> QuantityTensor:\n    return model.output\n",
        "def load() -> QuantityTensor:\n    yield model.output\n",
        "@decorate\ndef load() -> QuantityTensor:\n    return model.output\n",
        "def load() -> QuantityTensor | float:\n    return model.output\n",
        "def load() -> QuantityTensor:\n    return model.output\nload = other\n",
    ),
)
def test_ambiguous_helper_return_is_not_inferred(definition: str) -> None:
    source = "from bilt import QuantityTensor\n" + definition + "result = load().domain.dims\n"
    assert migrate_source(source, _RULES).source == source
    assert not _diagnostics(source)


def test_helper_binding_does_not_infer_shadowed_calls_or_function_attributes() -> None:
    source = (
        "from bilt import QuantityTensor\n"
        "def load() -> QuantityTensor:\n"
        "    return model.output\n"
        "def read(load):\n"
        "    return load().domain.dims\n"
        "result = load.domain.dims\n"
    )
    assert migrate_source(source, _RULES).source == source
    assert not _diagnostics(source)


def test_system_field_evidence_from_constructor_return_and_parameter() -> None:
    source = (
        "from bilt import Interface, Quantity, QuantityTensor, field, system\n"
        "type Mass = QuantityTensor\n"
        "@system\n"
        "class Model(metaclass=Interface):\n"
        "    mass: Mass = field()\n"
        "    ambiguous: Quantity | QuantityTensor = field()\n"
        "def load() -> Model:\n"
        "    return Model()\n"
        "def read(model: Model):\n"
        "    return model.mass.domain.dims, model.ambiguous.domain.dims\n"
        "result = Model().mass.domain.dims, load().mass.domain.dims\n"
    )
    expected = source.replace("mass.domain.dims", "mass.domain.axes")
    assert migrate_source(source, _RULES).source == expected
    assert _diagnostics(source) == ["Obsolete API name 'dims'; use 'axes' instead."] * 3
    assert not _diagnostics(expected)


def test_explicit_type_alias_is_not_a_constructor() -> None:
    source = (
        "from bilt import QuantityTensor\n"
        "type Mass = QuantityTensor\n"
        "def read(mass: Mass):\n"
        "    return mass.domain.dims\n"
        "result = Mass().domain.dims\n"
    )
    expected = source.replace("mass.domain.dims", "mass.domain.axes")
    assert migrate_source(source, _RULES).source == expected
    assert len(_diagnostics(source)) == 1


@pytest.mark.parametrize("decorator", ("@other", "@system\\n@other", ""))
def test_unknown_system_declarations_do_not_supply_field_evidence(decorator: str) -> None:
    source = (
        "from bilt import QuantityTensor, system\n"
        + decorator.replace("\\n", "\n")
        + "\nclass Model:\n    mass: QuantityTensor\n"
        "result = Model().mass.domain.dims\n"
    )
    assert migrate_source(source, _RULES).source == source
    assert not _diagnostics(source)


def test_unresolved_axis_finding_is_shared_without_rewriting() -> None:
    source = "from bilt import QuantityTensor\nresult = model.output\naxes = result.domain.dims\n"
    checker = ApiChecker(source, ast.parse(source), "model.py", "", {})
    checker.visit(checker.tree)
    result = migrate_source(source, _RULES)
    assert not checker.diagnostics
    assert result.source == source
    assert [warning.code for warning in checker.warnings] == ["BILT108"]
    assert result.notes == tuple(f"3: {warning.message}" for warning in checker.warnings)


def test_unrelated_domain_access_does_not_warn() -> None:
    source = "from other import Model\naxes = Model().domain.dims\n"
    checker = ApiChecker(source, ast.parse(source), "model.py", "", {})
    checker.visit(checker.tree)
    assert not checker.diagnostics
    assert not checker.warnings
    assert not migrate_source(source, _RULES).notes


def test_project_checker_and_migration_share_imported_return_evidence(tmp_path: Path) -> None:
    helper = tmp_path / "helper.py"
    helper.write_text(
        "from bilt import QuantityTensor\ndef load() -> QuantityTensor:\n    return other\n", encoding="utf-8"
    )
    consumer = tmp_path / "consumer.py"
    source = "from helper import load\naxes = load().domain.dims\n"
    consumer.write_text(source, encoding="utf-8")
    found = discover(consumer, tmp_path, ())
    assert len(found.errors) == 1
    assert "BILT107" in found.errors[0]
    assert not found.warnings
    assert migrate(consumer, write=True, selection=SourceSelection(tmp_path)) == 0
    assert consumer.read_text(encoding="utf-8") == source.replace(".dims", ".axes")
    assert not discover(consumer, tmp_path, ()).errors


_SYSTEM_GUARD_SOURCE = (
    "from bilt import Quantity, QuantityTensor, field, system\n"
    "@system\n"
    "class Model:\n"
    "    output: Quantity | QuantityTensor = field()\n"
)


def test_system_field_assertion_and_rebinding() -> None:
    source = _SYSTEM_GUARD_SOURCE + (
        "def read():\n"
        "    model = Model()\n"
        "    assert isinstance(model.output, QuantityTensor)\n"
        "    a = model.output.domain.dims\n"
        "    model = other\n"
        "    b = model.output.domain.dims\n"
    )
    expected = source.replace("a = model.output.domain.dims", "a = model.output.domain.axes")
    assert migrate_source(source, _RULES).source == expected
    assert _diagnostics(source) == ["Obsolete API name 'dims'; use 'axes' instead."]


@pytest.mark.parametrize(
    "operation",
    ("mutate(model)", "alias.output = other", "with context:\n        pass", "for value in values:\n        pass"),
)
def test_system_field_guard_does_not_survive_possible_mutation(operation: str) -> None:
    source = _SYSTEM_GUARD_SOURCE + (
        "def read(model: Model):\n"
        "    alias = model\n"
        "    assert isinstance(model.output, QuantityTensor)\n"
        "    a = model.output.domain.dims\n"
        f"    {operation}\n"
        "    b = model.output.domain.dims\n"
    )
    expected = source.replace("a = model.output.domain.dims", "a = model.output.domain.axes")
    assert migrate_source(source, _RULES).source == expected
    assert _diagnostics(source) == ["Obsolete API name 'dims'; use 'axes' instead."]


@pytest.mark.parametrize(
    ("condition", "true_branch", "false_branch"),
    (
        ("isinstance(t, Tensor) and flag", True, False),
        ("isinstance(t, Tensor) or flag", False, False),
        ("not isinstance(t, Tensor)", False, True),
        ("not isinstance(t, Tensor) or not flag", False, True),
        ("isinstance(t, Tensor) and mutate()", False, False),
    ),
)
def test_compound_guard_branches(condition: str, true_branch: bool, false_branch: bool) -> None:
    source = (
        "from bilt import Tensor\n"
        "def read(t, flag):\n"
        f"    if {condition}:\n"
        "        a = t.domain.dims\n"
        "    else:\n"
        "        b = t.domain.dims\n"
        "    return t.domain.dims\n"
    )
    expected = source
    if true_branch:
        expected = expected.replace("a = t.domain.dims", "a = t.domain.axes")
    if false_branch:
        expected = expected.replace("b = t.domain.dims", "b = t.domain.axes")
    assert migrate_source(source, _RULES).source == expected


def test_literal_unpacking_propagates_type_evidence() -> None:
    source = (
        "from bilt import QuantityTensor, Domain\n"
        "def read(t: QuantityTensor, d: Domain):\n"
        "    value, domain = t, d\n"
        "    a = value.domain.dims\n"
        "    b = domain.dims\n"
        "    value, domain = other, unknown\n"
        "    return value.domain.dims, domain.dims\n"
    )
    expected = source.replace("a = value.domain.dims", "a = value.domain.axes").replace(
        "b = domain.dims", "b = domain.axes"
    )
    assert migrate_source(source, _RULES).source == expected
    assert _diagnostics(source) == ["Obsolete API name 'dims'; use 'axes' instead."] * 2


def test_project_factory_wrapper_and_repeated_guarded_axis_reads(tmp_path: Path) -> None:
    producer = tmp_path / "producer.py"
    producer.write_text(
        _SYSTEM_GUARD_SOURCE + "def create(**values) -> Model:\n    return Model(**values)\n",
        encoding="utf-8",
    )
    consumer = tmp_path / "consumer.py"
    source = (
        "from bilt import QuantityTensor\n"
        "from producer import create\n"
        "def load(**overrides) -> object:\n"
        "    defaults = {'output': 1}\n"
        "    return create(**(defaults | overrides))\n"
        "def read():\n"
        "    model = load()\n"
        "    assert isinstance(model.output, QuantityTensor)\n"
        "    assert tuple(str(axis) for axis in model.output.domain.dims) == ('a', 'b') or tuple(\n"
        "        str(axis) for axis in model.output.domain.dims\n"
        "    ) == ('b', 'a')\n"
    )
    consumer.write_text(source, encoding="utf-8")
    found = discover(consumer, tmp_path, ())
    assert len(found.errors) == source.count(".domain.dims")
    assert all("BILT107" in error for error in found.errors)
    assert not found.warnings
    assert migrate(consumer, write=True, selection=SourceSelection(tmp_path)) == 0
    expected = source.replace(".dims", ".axes")
    assert consumer.read_text(encoding="utf-8") == expected
    assert not discover(consumer, tmp_path, ()).errors
    assert migrate(consumer, write=True, selection=SourceSelection(tmp_path)) == 0
    assert consumer.read_text(encoding="utf-8") == expected


@pytest.mark.parametrize(
    "definition",
    (
        "def load(Model) -> object:\n    return Model()\n",
        "def load() -> object:\n    Model = other\n    return Model()\n",
        "def load() -> object:\n    if flag:\n        return other\n    return Model()\n",
        "def load() -> object:\n    return Model()\nload = other\n",
        "def load() -> object:\n    return other()\n",
        "@decorate\ndef load() -> object:\n    return Model()\n",
    ),
)
def test_ambiguous_factory_wrapper_is_not_inferred(definition: str) -> None:
    source = (
        _SYSTEM_GUARD_SOURCE
        + definition
        + (
            "def read():\n"
            "    model = load()\n"
            "    assert isinstance(model.output, QuantityTensor)\n"
            "    return model.output.domain.dims\n"
        )
    )
    assert migrate_source(source, _RULES).source == source
    assert not _diagnostics(source)


@pytest.mark.parametrize("projection", ("convert(axis)", "str(axis, encoding)", "str(axis) if flag else other"))
def test_unknown_axis_projection_invalidates_field_guard(projection: str) -> None:
    source = _SYSTEM_GUARD_SOURCE + (
        "def read(model: Model):\n"
        "    assert isinstance(model.output, QuantityTensor)\n"
        f"    names = tuple({projection} for axis in model.output.domain.dims)\n"
        "    return model.output.domain.dims\n"
    )
    expected = source.replace("for axis in model.output.domain.dims", "for axis in model.output.domain.axes")
    assert migrate_source(source, _RULES).source == expected
    assert _diagnostics(source) == ["Obsolete API name 'dims'; use 'axes' instead."]


def test_shape_independent_quantity_has_specific_review() -> None:
    source = _SYSTEM_GUARD_SOURCE + (
        "def read(model: Model):\n    output = model.output\n    return output.domain.dims\n"
    )
    checker = ApiChecker(source, ast.parse(source), "model.py", "", {})
    checker.visit(checker.tree)
    result = migrate_source(source, _RULES)
    assert result.source == source
    assert not checker.diagnostics
    assert [warning.code for warning in checker.warnings] == ["BILT108"]
    assert "quantity shape is not established" in checker.warnings[0].message
    assert result.notes == tuple(f"7: {warning.message}" for warning in checker.warnings)
