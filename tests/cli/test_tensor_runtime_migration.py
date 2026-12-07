"""Regression coverage for legacy tensor checks and conservative shape dispatch."""

import ast

import pytest

from bilt._tooling.check.api import scan_api
from bilt._tooling.migrate.rules import migrate_source


@pytest.mark.parametrize(
    ("source", "expected"),
    (
        (
            (
                "from bilt import Quantity, Tensor, QuantityTensor\n"
                "def read(x: Quantity | Tensor):\n"
                "    return isinstance(x, Tensor)\n"
            ),
            "isinstance(x, (Tensor, QuantityTensor))",
        ),
        (
            "import bilt as b\ndef read(x: 'b.Quantity | b.Tensor'):\n    return isinstance(x, b.Tensor)\n",
            "isinstance(x, (b.Tensor, b.QuantityTensor))",
        ),
    ),
)
def test_explicit_mixed_check_and_migration_agree(source: str, expected: str) -> None:
    before = scan_api(source, ast.parse(source), "model.py", "", {})
    assert not before.diagnostics
    assert [item.code for item in before.warnings] == ["BILT109"]
    result = migrate_source(source)
    assert expected in result.source
    assert not result.notes
    after = scan_api(result.source, ast.parse(result.source), "model.py", "", {})
    assert not after.diagnostics
    assert not after.warnings
    assert migrate_source(result.source) == result


@pytest.mark.parametrize(
    ("expression", "attribute"),
    (
        ("x.domain if isinstance(x, T) else D.scalar()", "domain"),
        ("x.shape if isinstance(x, T) else ()", "shape"),
        ("x.ndim if isinstance(x, T) else 0", "ndim"),
        ("x.values if isinstance(x, T) else x.value if isinstance(x, Q) else x", "values"),
    ),
)
def test_untyped_shape_dispatch_requires_review(expression: str, attribute: str) -> None:
    source = (
        "from bilt import Domain as D, Tensor as T, Quantity as Q\n"
        "def read(inputs: dict[str, object]):\n"
        f"    return {{name: {expression} for name, x in inputs.items()}}\n"
    )
    result = migrate_source(source)
    assert result.source == source
    assert any(f".{attribute} dispatch" in note for note in result.notes)
    assert migrate_source(result.source) == result
    checked = scan_api(source, ast.parse(source), "model.py", "", {})
    assert not checked.diagnostics
    assert not checked.warnings


@pytest.mark.parametrize("annotation", ("Tensor", "Number"))
def test_explicit_unitless_dispatch_is_not_widened(annotation: str) -> None:
    source = (
        "from bilt import Domain, Number, Tensor\n"
        f"def read(x: {annotation}):\n"
        "    return x.domain if isinstance(x, Tensor) else Domain.scalar()\n"
    )
    result = migrate_source(source)
    assert result.source == source
    assert any(".domain dispatch" in note for note in result.notes)
    checked = scan_api(source, ast.parse(source), "model.py", "", {})
    assert not checked.diagnostics
    assert not checked.warnings


@pytest.mark.parametrize(
    "body",
    (
        "def read(Tensor, x):\n    return x.shape if isinstance(x, Tensor) else ()\n",
        "def read(isinstance, x):\n    return x.shape if isinstance(x, Tensor) else ()\n",
        "def read(x: Quantity | Tensor):\n    x = other()\n    return isinstance(x, Tensor)\n",
        "def read(x: Quantity | Tensor):\n    return [isinstance(x, Tensor) for x in xs]\n",
    ),
)
def test_shadowing_or_rebinding_does_not_trigger_widening(body: str) -> None:
    source = "from bilt import Quantity, Tensor\n" + body
    assert migrate_source(source).source == source
    checked = scan_api(source, ast.parse(source), "model.py", "", {})
    assert not checked.diagnostics
    assert not checked.warnings


def test_runtime_warning_does_not_reuse_axis_warning_code() -> None:
    source = (
        "from bilt import Quantity, Tensor\n"
        "def read(x: Quantity | Tensor, unknown):\n"
        "    return isinstance(x, Tensor), unknown.domain.dims\n"
    )
    checked = scan_api(source, ast.parse(source), "model.py", "", {})
    assert not checked.diagnostics
    assert {item.code for item in checked.warnings} == {"BILT108", "BILT109"}
