"""Numerical scalar blocks retain Bilt's original input boundary."""

import typing

import pytest

from bilt import Implementation, Interface, Quantity, equation, field, preview, solve_options, system, transform
from bilt._backend._jax._backend import JAX_BACKEND
from bilt._backend._python._backend import PYTHON_BACKEND
from bilt.core._structural_analysis._causalization_block_solver._backend import CausalizationStructuralAnalyzer
from bilt.errors import (
    BiltAnalysisError,
    BiltInvalidInitialGuessesError,
    BiltMissingInitialGuessesError,
    BiltNonlinearConvergenceError,
    BiltPreviewError,
    BiltUnsupportedSolveError,
)
from bilt.units import centimeter, meter
from bilt.units.dimensions import LENGTH

if typing.TYPE_CHECKING:
    from bilt._backend import BackendCase
    from bilt.core._evaluation_request import EvaluationRequest


@system
class Pair(metaclass=Interface):
    x: float = field()
    y: float = field()
    product: float = field()
    difference: float = field()
    total: float = field()


@equation
def product(x: float, y: float, product: float) -> bool:
    return x * y == product


@equation
def difference(x: float, y: float, difference: float) -> bool:
    return x - y == difference


@transform
def total(x: float, y: float) -> float:
    return x + y


model = Implementation(Pair, [product, difference, total])


def test_preview_opt_in() -> None:
    with pytest.raises(BiltPreviewError), solve_options(initial_guesses={"x": 3.0, "y": 2.0}):
        pass
    with model, pytest.raises(BiltAnalysisError):
        _ = Pair(product=6.0, difference=1.0).x


@pytest.mark.parametrize(("guess", "expected"), ((2.8, 3.0), (-1.8, -2.0)))
def test_root_selection_and_intermediate_reuse(guess: float, expected: float) -> None:
    with preview("nonlinear_solving"), solve_options(initial_guesses={"x": guess, "y": guess - 1}), model:
        pair = Pair(product=6.0, difference=1.0)
        assert pair.x == pytest.approx(expected)
        assert pair.y == pytest.approx(expected - 1)
        assert pair.total == pytest.approx(2 * expected - 1)


def test_missing_guess() -> None:
    with (
        preview("nonlinear_solving"),
        solve_options(initial_guesses={"x": 3.0}),
        model,
        pytest.raises(BiltMissingInitialGuessesError, match="missing initial guesses"),
    ):
        _ = Pair(product=6.0, difference=1.0).x


def test_nonconvergence() -> None:
    with (
        preview("nonlinear_solving"),
        solve_options(initial_guesses={"x": 2.0, "y": 1.0}),
        model,
        pytest.raises(BiltNonlinearConvergenceError),
    ):
        _ = Pair(product=-6.0, difference=1.0).x


def test_guesses_are_not_inputs() -> None:
    with (
        preview("nonlinear_solving"),
        solve_options(initial_guesses={"x": 3.0, "y": 2.0}),
        model,
        pytest.raises(BiltAnalysisError),
    ):
        _ = Pair(product=6.0).x


Length = typing.Annotated[Quantity, LENGTH]
Area = typing.Annotated[Quantity, LENGTH**2]


@system
class Rectangle(metaclass=Interface):
    x: Length = field()
    y: Length = field()
    area: Area = field()
    total_length: Length = field()


@equation
def area(x: Length, y: Length, area: Area) -> bool:
    return x * y == area


@equation
def total_length(x: Length, y: Length, total_length: Length) -> bool:
    return x + y == total_length


def test_quantity_guesses_are_converted_to_coherent_units() -> None:
    implementation = Implementation(Rectangle, [area, total_length])
    with (
        preview("nonlinear_solving"),
        solve_options(initial_guesses={"x": 290 * centimeter, "y": 210 * centimeter}),
        implementation,
    ):
        rectangle = Rectangle(area=6 * meter**2, total_length=5 * meter)
        assert rectangle.x.value == pytest.approx(3.0)
        assert rectangle.y.value == pytest.approx(2.0)


def test_bad_guess_units_are_rejected() -> None:
    implementation = Implementation(Rectangle, [area, total_length])
    with (
        preview("nonlinear_solving"),
        solve_options(initial_guesses={"x": 3.0, "y": 2 * meter}),
        implementation,
        pytest.raises(BiltInvalidInitialGuessesError),
    ):
        _ = Rectangle(area=6 * meter**2, total_length=5 * meter).x


def test_non_finite_guess_rejected() -> None:
    with (
        preview("nonlinear_solving"),
        solve_options(initial_guesses={"x": float("nan"), "y": 2.0}),
        model,
        pytest.raises(BiltInvalidInitialGuessesError, match="finite"),
    ):
        _ = Pair(product=6.0, difference=1.0).x


def test_linear_block_still_uses_direct_solve() -> None:
    @equation
    def sum_relation(x: float, y: float, product: float) -> bool:
        return x + y == product

    implementation = Implementation(Pair, [sum_relation, difference, total])
    with preview("nonlinear_solving"), solve_options(initial_guesses={}), implementation:
        pair = Pair(product=6.0, difference=2.0)
        assert pair.x == pytest.approx(4.0)
        assert pair.y == pytest.approx(2.0)


def test_three_unknowns() -> None:
    @system
    class Triple(metaclass=Interface):
        x: float = field()
        y: float = field()
        z: float = field()
        a: float = field()
        b: float = field()
        c: float = field()

    @equation
    def first(x: float, y: float, a: float) -> bool:
        return x * y == a

    @equation
    def second(y: float, z: float, b: float) -> bool:
        return y * z == b

    @equation
    def third(x: float, z: float, c: float) -> bool:
        return x + z == c

    implementation = Implementation(Triple, [first, second, third])
    with preview("nonlinear_solving"), solve_options(initial_guesses={"x": 2.9, "y": 2.1, "z": 4.1}), implementation:
        triple = Triple(a=6.0, b=8.0, c=7.0)
        assert triple.x == pytest.approx(3.0)
        assert triple.y == pytest.approx(2.0)
        assert triple.z == pytest.approx(4.0)


def test_missing_context_still_detects_nonlinear_block() -> None:
    with preview("nonlinear_solving"), model, pytest.raises(BiltMissingInitialGuessesError) as raised:
        _ = Pair(product=6.0, difference=1.0).x
    assert raised.value.missing == ("x", "y")
    assert raised.value.unknowns == ("x", "y")
    assert set(raised.value.equations) == {"product", "difference"}


def test_missing_guesses_do_not_poison_cached_plan() -> None:
    with preview("nonlinear_solving"), model:
        with pytest.raises(BiltMissingInitialGuessesError):
            _ = Pair(product=6.0, difference=1.0).x
        with solve_options(initial_guesses={"x": 2.8, "y": 1.8}):
            assert Pair(product=6.0, difference=1.0).x == pytest.approx(3.0)
        with solve_options(initial_guesses={"x": -1.8, "y": -2.8}):
            assert Pair(product=6.0, difference=1.0).x == pytest.approx(-2.0)
    with model, pytest.raises(BiltAnalysisError):
        _ = Pair(product=6.0, difference=1.0).x


def test_explicit_path_needs_no_guesses_even_with_preview(monkeypatch: pytest.MonkeyPatch) -> None:
    original = CausalizationStructuralAnalyzer.analyse

    def analyse(self: CausalizationStructuralAnalyzer, request: EvaluationRequest) -> BackendCase:
        assert not self.allow_nonlinear
        return original(self, request)

    monkeypatch.setattr(CausalizationStructuralAnalyzer, "analyse", analyse)
    with preview("nonlinear_solving"), model:
        assert Pair(x=3.0, product=6.0).y == pytest.approx(2.0)


def test_selected_jax_backend_reports_unsupported_solve() -> None:
    with preview("nonlinear_solving"), JAX_BACKEND, model, pytest.raises(BiltUnsupportedSolveError):
        _ = Pair(product=6.0, difference=1.0).x


def test_scope_restores_initial_guesses() -> None:
    with preview("nonlinear_solving"), model, solve_options(initial_guesses={"x": 2.8, "y": 1.8}):
        with solve_options(initial_guesses={"x": -1.8, "y": -2.8}):
            assert Pair(product=6.0, difference=1.0).x == pytest.approx(-2.0)
        assert Pair(product=6.0, difference=1.0).x == pytest.approx(3.0)


def test_no_preview_cache_leak_after_success() -> None:
    values: dict[str, object] = {"product": 6.0, "difference": 1.0}
    with preview("nonlinear_solving"), solve_options(initial_guesses={"x": 2.8, "y": 1.8}):
        assert model.evaluate(values, "x", PYTHON_BACKEND) == pytest.approx(3.0)
    with pytest.raises(BiltAnalysisError):
        model.evaluate(values, "x", PYTHON_BACKEND)


@pytest.mark.parametrize("guess", (True, complex(1, 2), [1.0], "3.0"))
def test_invalid_guess_shapes_and_types(guess: object) -> None:
    with (
        preview("nonlinear_solving"),
        model,
        solve_options(initial_guesses={"x": guess, "y": 2.0}),
        pytest.raises(BiltInvalidInitialGuessesError) as raised,
    ):
        _ = Pair(product=6.0, difference=1.0).x
    assert raised.value.port == "x"


def test_preview_does_not_make_underdetermined_system_solvable() -> None:
    with preview("nonlinear_solving"), model, pytest.raises(BiltAnalysisError):
        _ = Pair(product=6.0).x
