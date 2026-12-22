"""Exercise Python equation code reuse through public model evaluation."""

import dataclasses
import typing

from bilt import (
    PYTHON_BACKEND,
    Implementation,
    Interface,
    Tensor,
    axis,
    equation,
    evaluation_batch,
    field,
    system,
    tensor,
)
from bilt.core._structural_analysis import _realize

if typing.TYPE_CHECKING:
    import ast

    import numpy as np
    import pytest

    from bilt.symbolic._tree import Tree


time = axis("time")


@system
class Average(metaclass=Interface):
    values: Tensor = field()
    average: float = field()


@equation
def average(values: Tensor, average: float) -> bool:
    return average == values.mean(time)


def test_batch_reuses_equation_code_with_fresh_backend_bindings(monkeypatch: pytest.MonkeyPatch) -> None:
    first = Implementation(Average, [average])
    second = Implementation(Average, [average])
    later = Implementation(Average, [average])
    mean = PYTHON_BACKEND.intrinsic_bindings.mean
    original = _realize.tree_to_functiondef
    generated: list[str] = []

    def count(tree: Tree, *, name: str, parameter_order: tuple[str, ...]) -> ast.FunctionDef:
        generated.append(name)
        return original(tree, name=name, parameter_order=parameter_order)

    def shifted_mean(values: np.ndarray, *args: object, **kwargs: object) -> object:
        return mean(values, *args, **kwargs) + 10.0

    monkeypatch.setattr(_realize, "tree_to_functiondef", count)
    inputs: dict[str, object] = {"values": tensor([1.0, 3.0], over=time)}
    expected_first, expected_shifted = 2.0, 12.0
    with evaluation_batch():
        assert first.evaluate(inputs, "average", PYTHON_BACKEND) == expected_first
        shifted = dataclasses.replace(PYTHON_BACKEND.intrinsic_bindings, mean=shifted_mean)
        monkeypatch.setattr(PYTHON_BACKEND, "intrinsic_bindings", shifted)
        with evaluation_batch():
            assert second.evaluate(inputs, "average", PYTHON_BACKEND) == expected_shifted
        assert first.evaluate(inputs, "average", PYTHON_BACKEND) == expected_first
        assert generated == ["average"]

    with evaluation_batch():
        assert later.evaluate(inputs, "average", PYTHON_BACKEND) == expected_shifted
    assert generated == ["average", "average"]
