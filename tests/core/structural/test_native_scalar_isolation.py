"""Exercise repeated-target native isolation through realisation and both backends."""

import typing
from unittest.mock import patch

import pytest

from bilt import Implementation, Interface, equation, field, system
from bilt.symbolic._isolation import _isolate as isolation
from bilt.symbolic._native_ir import NativeEquationForest

if typing.TYPE_CHECKING:
    from bilt._backend import Backend


@system
class AffineChain(metaclass=Interface):
    x: float = field()
    y: float = field()
    a: float = field()
    b: float = field()
    c: float = field()
    d: float = field()


@equation
def balance(x: float, a: float, b: float, c: float, d: float) -> bool:
    return a * x + b == c * x + d


@equation
def link(x: float, y: float, a: float) -> bool:
    return y + a * y == x


def test_repeated_target_realises_native_affine_chain(backend: Backend) -> None:
    model = Implementation(AffineChain, [balance, link])
    with (
        patch.object(
            NativeEquationForest, "isolate_affine", autospec=True, side_effect=NativeEquationForest.isolate_affine
        ) as native,
        patch.object(isolation, "_isolate_affine_reference", side_effect=AssertionError("Python affine isolation")),
    ):
        assert model.evaluate({"a": 3.0, "b": 2.0, "c": 1.0, "d": 10.0}, "y", backend) == pytest.approx(1.0)
        assert {query.args[1] for query in native.call_args_list} >= {"x", "y"}


@equation
def inverse_balance(x: float, a: float, b: float, c: float, d: float) -> bool:
    return a * (x + b) == c + d


@equation
def inverse_link(x: float, y: float, a: float, b: float) -> bool:
    return a * y + b == x


def test_single_target_realises_native_inverse_chain(backend: Backend) -> None:
    model = Implementation(AffineChain, [inverse_balance, inverse_link])
    with (
        patch.object(
            NativeEquationForest, "isolate_inverse", autospec=True, side_effect=NativeEquationForest.isolate_inverse
        ) as native,
        patch.object(
            isolation, "_isolate_single_occurrence_reference", side_effect=AssertionError("Python inverse rules")
        ),
    ):
        assert model.evaluate({"a": 2.0, "b": 1.0, "c": 2.0, "d": 8.0}, "y", backend) == pytest.approx(1.5)
        assert {query.args[1].head.value for query in native.call_args_list} >= {"x", "y"}
