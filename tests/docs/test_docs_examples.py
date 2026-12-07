import inspect
import runpy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HELPERS = runpy.run_path(str(ROOT / "scripts" / "docs_examples.py"))
model_source = HELPERS["model_source"]
load_model = HELPERS["load_model"]


def test_load_displayed_model_preserves_source_and_isolates_modules(tmp_path: Path) -> None:
    guide = tmp_path / "example.md"
    guide.write_text(
        '<!-- model-source: start -->\n\n```python exec="off"\n'
        "def result():\n    return 42\n```\n\n"
        '```python exec="on"\nraise AssertionError\n```\n\n'
        "<!-- model-source: end -->\n",
        encoding="utf-8",
    )
    first = load_model(guide)
    second = load_model(guide)
    expected_result = 42
    assert first.result() == second.result() == expected_result
    assert first is not second
    assert first.__file__ != second.__file__
    assert sys.modules[first.__name__] is first
    assert inspect.getsource(first.result) == "def result():\n    return 42\n"


def test_named_blocks_follow_requested_order(tmp_path: Path) -> None:
    guide = tmp_path / "example.md"
    guide.write_text(
        '<!-- model-source: second -->\n\n```python exec="off"\n'
        "result = value + 1\n```\n\n"
        '<!-- model-source: first -->\n\n```python exec="off"\n'
        "value = 2\n```\n",
        encoding="utf-8",
    )
    expected_result = 3
    assert load_model(guide, blocks=("first", "second")).result == expected_result


def test_missing_marker_fails_clearly(tmp_path: Path) -> None:
    guide = tmp_path / "example.md"
    guide.write_text("# Example\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected exactly one"):
        model_source(guide, blocks=("missing",))


def test_explicit_module_name_supports_self_import(tmp_path: Path) -> None:
    guide = tmp_path / "example.md"
    guide.write_text(
        '<!-- model-source: self-import -->\n\n```python exec="off"\n'
        "value = 7\n\n"
        "def result():\n"
        "    from bilt_docs_test_self_import import value\n"
        "    return value\n```\n",
        encoding="utf-8",
    )
    module = load_model(guide, blocks=("self-import",), module_name="bilt_docs_test_self_import")
    expected_result = 7
    assert module.result() == expected_result
    assert sys.modules["bilt_docs_test_self_import"] is module
