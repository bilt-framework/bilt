"""Exercise shared project bindings without importing model modules."""

import ast

from bilt._tooling.source.index import SourceFile, build_exports, resolve_export
from bilt._tooling.source.lexical import FunctionReturn, InferredKind


def _source(module: str, source: str) -> SourceFile:
    return SourceFile(f"{module.replace('.', '/')}.py", source, ast.parse(source), module)


def test_project_exports_resolve_annotated_helpers_and_aliases() -> None:
    producer = _source(
        "pkg.producer", "from bilt import QuantityTensor\ndef load() -> QuantityTensor:\n    return other\n"
    )
    consumer = _source("pkg.consumer", "from .producer import load as read\nresult = read()\n")
    exports = build_exports([consumer, producer])
    expected = FunctionReturn(InferredKind("bilt.QuantityTensor"))
    assert resolve_export("pkg.consumer.read", exports) == expected
    assert resolve_export("pkg.consumer.result", exports) == expected.kind


def test_project_exports_preserve_decorated_function_evidence() -> None:
    source = _source("model", "from bilt import equation\n@equation\ndef calculate(x):\n    return x\n")
    assert resolve_export("model.calculate", build_exports([source])) == InferredKind("bilt.equation")


def test_circular_export_aliases_are_not_evidence() -> None:
    first = _source("first", "from second import value\n")
    second = _source("second", "from first import value\n")
    exports = build_exports([first, second])
    assert resolve_export("first.value", exports) is None or "first.value" not in exports
    assert resolve_export("second.value", exports) is None or "second.value" not in exports


def test_project_exports_preserve_system_field_evidence() -> None:
    producer = _source(
        "pkg.producer",
        "from bilt import QuantityTensor, system\n"
        "type Mass = QuantityTensor\n"
        "@system\nclass Model:\n    mass: Mass\n"
        "def load() -> Model:\n    return Model()\n",
    )
    consumer = _source("pkg.consumer", "from .producer import load\nresult = load().mass\n")
    exports = build_exports([consumer, producer])
    assert resolve_export("pkg.consumer.result", exports) == InferredKind("bilt.QuantityTensor")
