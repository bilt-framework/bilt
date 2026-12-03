"""Conservation-guided elimination of one unknown inside an ordinary SCC."""

from typing import Annotated

import pytest

from bilt import Implementation, Interface, Quantity, equation, field, system
from bilt._backend._errors import BiltLinearSolveError
from bilt._backend._python import PYTHON_BACKEND
from bilt.experimental import discover_coupled_eliminations
from bilt.experimental._evaluation import lower_scalar_values
from bilt.units import fraction, kilowatt, watt
from bilt.units.dimensions import DIMENSIONLESS, POWER

Power = Annotated[Quantity, POWER]
Ratio = Annotated[Quantity, DIMENSIONLESS]

_RESIDUAL_TOLERANCE = 1e-9


@system
class Exchange(metaclass=Interface):
    a: Power = field()
    b: Power = field()
    p: Power = field()
    q: Power = field()
    k: Ratio = field()


@equation
def first(a: Power, p: Power, q: Power, k: Ratio) -> bool:
    return p == a + k * (q - p)


@equation
def second(b: Power, p: Power, q: Power, k: Ratio) -> bool:
    return q == b - k * (q - p)


@pytest.mark.parametrize("gain", (0.0, 0.25, 1.0, 10.0))
@pytest.mark.parametrize("output", ("p", "q"))
def test_conservation_reduces_coupled_exchange(gain: float, output: str) -> None:
    model = Implementation(Exchange, [first, second])
    inputs: dict[str, object] = {"a": 0.1 * kilowatt, "b": 40.0 * watt, "k": gain * fraction}
    discovery = discover_coupled_eliminations(model, inputs.keys(), output)
    assert discovery.cyclic_blocks == 1
    assert {candidate.eliminated for candidate in discovery.candidates} == {"p", "q"}
    expected_p = (100.0 * (1.0 + gain) + 40.0 * gain) / (1.0 + 2.0 * gain)
    expected = {"p": expected_p, "q": 140.0 - expected_p}
    for candidate in discovery.candidates:
        weights = candidate.certificate.source_coefficients
        assert weights.keys() == {"first", "second"}
        assert weights["first"] == weights["second"] != 0
        assert len(candidate.reduced_rows) == len(candidate.reduced_unknowns) == 1
        assert candidate.original_nonzeros == len(candidate.unknowns) ** 2
        assert candidate.reduced_nonzeros == 1
        control = candidate.evaluate_original(inputs)
        assert lower_scalar_values(model, "control", control.values) == pytest.approx(expected)
        result = candidate.evaluate(inputs)
        assert lower_scalar_values(model, "reduced", result.values) == pytest.approx(expected)
        assert max(result.relative_errors.values()) <= _RESIDUAL_TOLERANCE
        original = {name: model.evaluate(inputs, name, PYTHON_BACKEND) for name in expected}
        assert lower_scalar_values(model, "original", original) == pytest.approx(expected)


@pytest.mark.parametrize("b", (40.0, 100.0))
def test_singular_reduced_system_is_not_accepted(b: float) -> None:
    model = Implementation(Exchange, [first, second])
    inputs: dict[str, object] = {"a": 100.0 * watt, "b": b * watt, "k": -0.5 * fraction}
    discovery = discover_coupled_eliminations(model, inputs.keys(), "p")
    assert discovery.candidates
    for candidate in discovery.candidates:
        with pytest.raises(BiltLinearSolveError, match="singular"):
            candidate.evaluate(inputs)
        with pytest.raises(BiltLinearSolveError, match="singular"):
            candidate.evaluate_original(inputs)
    with pytest.raises(BiltLinearSolveError, match="singular"):
        model.evaluate(inputs, "p", PYTHON_BACKEND)


def test_reversed_input_boundary_requires_no_coupled_elimination() -> None:
    model = Implementation(Exchange, [first, second])
    discovery = discover_coupled_eliminations(model, ("p", "q", "k"), "a")
    assert discovery.cyclic_blocks == 0
    assert not discovery.candidates


@system
class ThreeStreams(metaclass=Interface):
    a: Power = field()
    b: Power = field()
    c: Power = field()
    p: Power = field()
    q: Power = field()
    r: Power = field()
    k: Ratio = field()


@equation
def stream_p(a: Power, p: Power, q: Power, k: Ratio) -> bool:
    return p == a + k * (q - p)


@equation
def stream_q(b: Power, p: Power, q: Power, r: Power, k: Ratio) -> bool:
    return q == b + k * (p - q) + k * (r - q)


@equation
def stream_r(c: Power, q: Power, r: Power, k: Ratio) -> bool:
    return r == c + k * (q - r)


def test_three_stream_block_reduces_dimension_and_reconstructs_all_unknowns() -> None:
    model = Implementation(ThreeStreams, [stream_p, stream_q, stream_r])
    inputs: dict[str, object] = {"a": 100.0 * watt, "b": 60.0 * watt, "c": 20.0 * watt, "k": 1.0 * fraction}
    discovery = discover_coupled_eliminations(model, inputs.keys(), "q")
    assert discovery.cyclic_blocks == 1
    assert {candidate.eliminated for candidate in discovery.candidates} == {"p", "q", "r"}
    for candidate in discovery.candidates:
        assert len(candidate.reduced_rows) == len(candidate.unknowns) - 1
        result = candidate.evaluate(inputs)
        assert lower_scalar_values(model, "reduced", result.values) == pytest.approx({"p": 80.0, "q": 60.0, "r": 40.0})
        assert max(result.relative_errors.values()) <= _RESIDUAL_TOLERANCE


@equation
def independent_second(b: Power, p: Power, q: Power, other_gain: Ratio) -> bool:
    return q == b - other_gain * (q - p)


def test_no_constant_coefficient_balance_is_reported_without_guessing() -> None:
    model = Implementation(Exchange, [first, independent_second])
    discovery = discover_coupled_eliminations(model, ("a", "b", "k", "other_gain"), "p")
    assert discovery.cyclic_blocks == 1
    assert not discovery.candidates
    assert ("p", "q") in discovery.skipped_blocks
