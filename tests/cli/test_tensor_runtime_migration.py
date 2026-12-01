"""Regression coverage for shape-sensitive runtime-check migrations."""

import ast

import pytest

from bilt._tooling.check.api import scan_api
from bilt._tooling.migrate.rules import migrate_source


@pytest.mark.parametrize(
    "expression",
    (
        "x.domain if isinstance(x, T) else D.scalar()",
        "x.shape if isinstance(x, T) else ()",
        "x.ndim if isinstance(x, T) else 0",
        "x.values if isinstance(x, T) else x.value if isinstance(x, Q) else x",
    ),
)
def test_shape_dispatch_migrates_and_clears_checker(expression: str) -> None:
    source = (
        "from bilt import Domain as D, Tensor as T, Quantity as Q, QuantityTensor as QT\n"
        "def domains(inputs: dict[str, object]):\n"
        f"    return {{name: {expression} for name, x in inputs.items()}}\n"
    )
    before = scan_api(source, ast.parse(source), "model.py", "", {})
    assert [item.code for item in before.diagnostics] == ["BILT108"]
    result = migrate_source(source)
    assert "isinstance(x, (T, QT))" in result.source
    assert not result.notes
    assert not scan_api(result.source, ast.parse(result.source), "model.py", "", {}).diagnostics
    assert migrate_source(result.source) == result


def test_module_alias_and_import_insertion() -> None:
    source = "import bilt as b\nresult = [x.domain if isinstance(x, b.Tensor) else b.Domain.scalar() for x in xs]\n"
    result = migrate_source(source)
    assert result.source == source.replace("isinstance(x, b.Tensor)", "isinstance(x, (b.Tensor, b.QuantityTensor))")
    assert not result.notes


@pytest.mark.parametrize(
    "body",
    (
        "def f(x: Tensor):\n    return x.domain if isinstance(x, Tensor) else Domain.scalar()\n",
        "def f(x: Number):\n    return x.shape if isinstance(x, Tensor) else ()\n",
        "def f(x):\n    return x.values if isinstance(x, Tensor) else x\n",
        "def f(x):\n    return x.domain if isinstance(x, Tensor) else custom()\n",
        "def f(x):\n    return y.domain if isinstance(x, Tensor) else Domain.scalar()\n",
        "def f(x):\n    return isinstance(x, Tensor)\n",
    ),
)
def test_ambiguous_and_unitless_checks_are_not_widened(body: str) -> None:
    source = "from bilt import Domain, Number, Tensor\n" + body
    result = migrate_source(source)
    assert result.source == source
    assert result.notes
    assert not scan_api(source, ast.parse(source), "model.py", "", {}).diagnostics


def test_shadowed_tensor_and_builtin_are_ignored() -> None:
    source = (
        "from bilt import Tensor, Domain\n"
        "def f(Tensor, x):\n"
        "    return x.domain if isinstance(x, Tensor) else Domain.scalar()\n"
        "def g(isinstance, x):\n"
        "    return x.domain if isinstance(x, Tensor) else Domain.scalar()\n"
    )
    result = migrate_source(source)
    assert result.source == source
    assert not result.notes
    assert not scan_api(source, ast.parse(source), "model.py", "", {}).diagnostics
