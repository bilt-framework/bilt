"""ODE regions use ordinary equations, named trajectories and the existing planner."""

import typing

import numpy as np
import pytest

from bilt import (
    JAX_BACKEND,
    Implementation,
    Interface,
    Quantity,
    QuantityTensor,
    Tensor,
    at,
    axis,
    equation,
    field,
    grad,
    preview,
    solve_options,
    system,
    tensor,
)
from bilt._backend._python._backend import PythonBackend
from bilt.core._errors import BiltAnalysisError, BiltDefinitionError, BiltEvaluationError
from bilt.errors import BiltPreviewError
from bilt.units.dimensions import LENGTH, TIME
from bilt.units.units import meter, second

if typing.TYPE_CHECKING:
    from bilt._backend import BackendCallable, BackendCase
    from bilt.core._system._instance import SystemInstance

SAMPLE = axis("sample")


@system
class Oscillator(metaclass=Interface):
    t: Tensor = field()
    x: Tensor = field()
    v: Tensor = field()
    k: float = field()
    a: Tensor = field()
    x0: float = field()
    v0: float = field()


@equation
def position(t: float, x: float, v: float) -> bool:
    return v == grad(x, wrt=t, preview=True)


@equation
def acceleration(t: float, v: float, a: float) -> bool:
    return a == grad(v, wrt=t, preview=True)


@equation
def force(a: float, x: float, k: float) -> bool:
    return a == -k * x


@equation
def initial_x(t: float, x: float, x0: float) -> bool:
    return x0 == at(x, wrt=t, where=0, preview=True)


@equation
def initial_v(t: float, v: float, v0: float) -> bool:
    return v0 == at(v, wrt=t, where=0, preview=True)


ROWS = (position, acceleration, force, initial_x, initial_v)
OSCILLATOR = Implementation(Oscillator, ROWS)


def test_shared_solve_and_instance_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    from scipy import integrate  # noqa: PLC0415

    original = integrate.solve_ivp
    calls = []

    def counted(*args: typing.Any, **kwargs: typing.Any) -> typing.Any:  # noqa: ANN401
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(integrate, "solve_ivp", counted)
    times = np.linspace(0, 2, 21)
    with OSCILLATOR:
        model = Oscillator(t=tensor(times, over=SAMPLE), k=4.0, x0=1.0, v0=0.0)
        np.testing.assert_allclose(model.x.values, np.cos(2 * times), atol=3e-8)
        np.testing.assert_allclose(model.v.values, -2 * np.sin(2 * times), atol=5e-8)
        np.testing.assert_allclose(model.a.values, -4 * np.cos(2 * times), atol=1e-7)
        assert model.x.domain == model.t.domain
        assert len(calls) == 1
        other = Oscillator(t=tensor(times, over=SAMPLE), k=4.0, x0=2.0, v0=0.0)
        np.testing.assert_allclose(other.a.values, -8 * np.cos(2 * times), atol=2e-7)
        np.testing.assert_allclose(other.v.values, -4 * np.sin(2 * times), atol=1e-7)
        assert len(calls) == 2  # noqa: PLR2004


def test_preview_opt_in() -> None:
    with pytest.raises(BiltPreviewError):

        @equation
        def disabled(t: float, x: float) -> bool:
            return 0 == at(x, wrt=t, where=0)


def test_missing_initial_condition() -> None:
    with (
        Implementation(Oscillator, ROWS[:-1]),
        pytest.raises(BiltDefinitionError, match="gradient"),
    ):
        _ = Oscillator(t=tensor([0.0, 1.0], over=SAMPLE), k=1.0, x0=1.0, v0=0.0).x


@equation
def extra_constraint(x: float, v: float) -> bool:
    return x == v


def test_additional_state_constraint_is_not_discarded() -> None:
    with (
        Implementation(Oscillator, (*ROWS, extra_constraint)),
        pytest.raises(BiltAnalysisError, match="Overconstrained"),
    ):
        _ = Oscillator(t=tensor([0.0, 1.0], over=SAMPLE), k=1.0, x0=1.0, v0=0.0).x


@pytest.mark.parametrize("times", ([0.0, 0.0], [0.0, float("nan")], [-1.0, 0.0], [1.0, 0.0]))
def test_invalid_output_coordinates(times: list[float]) -> None:
    with OSCILLATOR, pytest.raises(BiltEvaluationError):
        _ = Oscillator(t=tensor(times, over=SAMPLE), k=1.0, x0=1.0, v0=0.0).x


def test_unsupported_backend() -> None:
    with JAX_BACKEND, OSCILLATOR, pytest.raises(BiltAnalysisError, match="Python backend"):
        _ = Oscillator(t=tensor([0.0, 1.0], over=SAMPLE), k=1.0, x0=1.0, v0=0.0).x


def test_ode_plans_use_selected_backend_and_cache_separately() -> None:
    class TrackingBackend(PythonBackend):
        def __init__(self) -> None:
            super().__init__()
            self.cases = 0

        def chain_case(self, case: BackendCase) -> BackendCallable:
            self.cases += 1
            return super().chain_case(case)

    a, b = TrackingBackend(), TrackingBackend()
    for backend in (a, b):
        with backend, OSCILLATOR:
            model = Oscillator(t=tensor([0.0, 1.0], over=SAMPLE), k=1.0, x0=1.0, v0=0.0)
            np.testing.assert_allclose(model.x.values, np.cos([0.0, 1.0]), atol=3e-8)
            assert backend.cases == 3  # noqa: PLR2004 - initial, RHS and outer case
            with preview("nonlinear_solving"):
                other = Oscillator(t=tensor([0.0, 1.0], over=SAMPLE), k=1.0, x0=2.0, v0=0.0)
                np.testing.assert_allclose(other.x.values, 2 * np.cos([0.0, 1.0]), atol=6e-8)
            assert backend.cases == 3  # noqa: PLR2004 - unrelated preview leaves the ODE cache intact


Length = typing.Annotated[Quantity, LENGTH]
Time = typing.Annotated[Quantity, TIME]
Speed = typing.Annotated[Quantity, LENGTH / TIME]


@system
class Motion(metaclass=Interface):
    t: typing.Annotated[QuantityTensor, TIME] = field()
    x: typing.Annotated[QuantityTensor, LENGTH] = field()
    x0: Length = field()
    t0: Time = field()
    speed: Speed = field()


@equation
def motion(t: Time, x: Length, speed: Speed) -> bool:
    return speed == grad(x, wrt=t, preview=True)


@equation
def start(t: Time, x: Length, x0: Length, t0: Time) -> bool:
    return x0 == at(x, wrt=t, where=t0, preview=True)


def test_dimensioned_nonzero_initial_coordinate_and_trajectory() -> None:
    with Implementation(Motion, [motion, start]):
        model = Motion(
            t=tensor([3.0, 4.0, 5.0], over=SAMPLE, unit=second),
            t0=2.0 * second,
            x0=5.0 * meter,
            speed=2.0 * meter / second,
        )
        assert model.x.unit == meter
        assert model.x.domain == model.t.domain
        np.testing.assert_allclose(model.x.values, [7.0, 9.0, 11.0])


@equation
def sum_rates(t: float, x: float, v: float) -> bool:
    return -x + v == grad(x, wrt=t, preview=True) + grad(v, wrt=t, preview=True)


@equation
def difference_rates(t: float, x: float, v: float) -> bool:
    return x + v == grad(x, wrt=t, preview=True) - grad(v, wrt=t, preview=True)


def test_implicit_coupled_linear_rates() -> None:
    times = np.linspace(0, 2, 13)
    with Implementation(Oscillator, [sum_rates, difference_rates, initial_x, initial_v]):
        model = Oscillator(t=tensor(times, over=SAMPLE), x0=1.0, v0=0.0)
        np.testing.assert_allclose(model.x.values, np.cos(times), atol=3e-8)
        np.testing.assert_allclose(model.v.values, -np.sin(times), atol=3e-8)


@equation
def nonlinear_rate(t: float, x: float, k: float) -> bool:
    return -k * x**2 == grad(x, wrt=t, preview=True)


def test_nonlinear_single_state() -> None:
    times = np.linspace(0, 3, 17)
    with Implementation(Oscillator, [nonlinear_rate, initial_x]):
        model = Oscillator(t=tensor(times, over=SAMPLE), x0=2.0, k=3.0)
        np.testing.assert_allclose(model.x.values, 2 / (1 + 6 * times), rtol=5e-8)


@equation
def nonlinear_product(a: float, b: float, x: float) -> bool:
    return a * b == x**2


@equation
def nonlinear_difference(a: float, b: float) -> bool:
    return a == b


def test_coupled_nonlinear_algebraic_region_is_not_silently_enabled() -> None:
    with (
        Implementation(
            Oscillator, [position, acceleration, nonlinear_product, nonlinear_difference, initial_x, initial_v]
        ),
        preview("nonlinear_solving"),
        solve_options(initial_guesses={"a": 1.0, "b": 1.0}),
        pytest.raises(BiltAnalysisError),
    ):
        _ = Oscillator(t=tensor([0.0, 1.0], over=SAMPLE), x0=1.0, v0=0.0).x


@equation
def later_initial_v(t: float, v: float, v0: float) -> bool:
    return v0 == at(v, wrt=t, where=1, preview=True)


def test_conflicting_initial_locations() -> None:
    with (
        Implementation(Oscillator, [position, acceleration, force, initial_x, later_initial_v]),
        pytest.raises(BiltEvaluationError, match="same initial coordinate"),
    ):
        _ = Oscillator(t=tensor([1.0, 2.0], over=SAMPLE), k=1.0, x0=1.0, v0=0.0).x


def test_single_sample_at_initial_point() -> None:
    with OSCILLATOR:
        model = Oscillator(t=tensor([0.0], over=SAMPLE), k=4.0, x0=3.0, v0=2.0)
        np.testing.assert_array_equal(model.x.values, [3.0])
        np.testing.assert_array_equal(model.v.values, [2.0])


def test_supplied_trajectory_rejected() -> None:
    with OSCILLATOR, pytest.raises(BiltAnalysisError, match="not supplied states"):
        _ = Oscillator(t=tensor([0.0, 1.0], over=SAMPLE), x=tensor([1.0, 0.0], over=SAMPLE), k=1.0, v0=0.0).v


def test_labelled_trajectory_retains_coordinate_labels() -> None:
    from bilt import preview  # noqa: PLC0415

    with preview("coordinate_connectivity"):
        coordinates = tensor({"start": 0.0, "middle": 0.5, "end": 1.0}, over=SAMPLE)
    with OSCILLATOR:
        model = Oscillator(t=coordinates, k=1.0, x0=1.0, v0=0.0)
        assert model.x.coordinate_axes == coordinates.coordinate_axes
        np.testing.assert_allclose(model.x.values, np.cos(coordinates.values), atol=3e-8)


def test_prefetch_of_coupled_state_and_derived_outputs() -> None:
    from bilt.core._system._dispatch import _prefetch_outputs  # noqa: PLC0415

    times = np.linspace(0, 1, 7)
    with OSCILLATOR:
        model = Oscillator(t=tensor(times, over=SAMPLE), k=1.0, x0=1.0, v0=0.0)
        _prefetch_outputs(typing.cast("SystemInstance", model), ("a", "x", "v"))
        np.testing.assert_allclose(model.a.values, -np.cos(times), atol=3e-8)
        np.testing.assert_allclose(model.x.values, np.cos(times), atol=3e-8)
        np.testing.assert_allclose(model.v.values, -np.sin(times), atol=3e-8)


def test_nonfinite_initial_state() -> None:
    with OSCILLATOR, pytest.raises(BiltEvaluationError, match="finite"):
        _ = Oscillator(t=tensor([0.0, 1.0], over=SAMPLE), k=1.0, x0=float("inf"), v0=0.0).x


@equation
def potential(U: float, k: float, x: float) -> bool:  # noqa: N803
    return U == 0.5 * k * x**2


@equation
def force_from_potential(a: float, U: float, x: float) -> bool:  # noqa: N803
    return a == -grad(U, wrt=x, preview=True)


def test_algebraic_gradient_and_formal_rates_in_one_implementation() -> None:
    times = np.linspace(0, 2, 21)
    with Implementation(Oscillator, [position, acceleration, potential, force_from_potential, initial_x, initial_v]):
        model = Oscillator(t=tensor(times, over=SAMPLE), k=4.0, x0=1.0, v0=0.0)
        np.testing.assert_allclose(model.x.values, np.cos(2 * times), atol=3e-8)
        np.testing.assert_allclose(model.a.values, -4 * np.cos(2 * times), atol=1e-7)


@equation
def direct_potential_rate(t: float, v: float, U: float, x: float) -> object:  # noqa: N803
    return grad(v, wrt=t, preview=True) == -grad(U, wrt=x, preview=True)


def test_algebraic_gradient_and_formal_rate_in_same_equation() -> None:
    times = np.linspace(0, 2, 21)
    with Implementation(Oscillator, [position, direct_potential_rate, potential, initial_x, initial_v]):
        model = Oscillator(t=tensor(times, over=SAMPLE), k=4.0, x0=1.0, v0=0.0)
        np.testing.assert_allclose(model.x.values, np.cos(2 * times), atol=3e-8)
        np.testing.assert_allclose(model.v.values, -2 * np.sin(2 * times), atol=5e-8)


@equation
def total_energy_rate(t: float, U: float, p: float) -> bool:  # noqa: N803
    return p == grad(U, wrt=t, preview=True)


def test_unsupported_total_trajectory_derivative_is_not_zeroed() -> None:
    with (
        Implementation(Oscillator, [*ROWS, potential, total_energy_rate]),
        pytest.raises(BiltDefinitionError, match="state-dependent expression"),
    ):
        _ = Oscillator(t=tensor([0.0, 1.0], over=SAMPLE), k=4.0, x0=1.0, v0=0.0).x


@equation
def explicit_partial(t: float, x: float, a: float) -> bool:
    return a == grad(t * x, wrt=t, independent=(t, x), preview=True)


def test_explicit_independent_boundary_retains_partial_derivative_semantics() -> None:
    times = np.linspace(0, 2, 21)
    with Implementation(Oscillator, [position, acceleration, explicit_partial, initial_x, initial_v]):
        model = Oscillator(t=tensor(times, over=SAMPLE), x0=1.0, v0=0.0)
        np.testing.assert_allclose(model.x.values, np.cosh(times), atol=5e-8)


@equation
def time_forcing(t: float, a: float) -> bool:
    return a == grad(t**2, wrt=t, preview=True)


def test_algebraic_coordinate_gradient_without_evolving_dependency() -> None:
    times = np.linspace(0, 2, 21)
    with Implementation(Oscillator, [position, acceleration, time_forcing, initial_x, initial_v]):
        model = Oscillator(t=tensor(times, over=SAMPLE), x0=0.0, v0=0.0)
        np.testing.assert_allclose(model.v.values, times**2, atol=1e-8)
        np.testing.assert_allclose(model.x.values, times**3 / 3, atol=1e-8)


def test_point_condition_requires_formal_rate_not_explicit_partial() -> None:
    @equation
    def partial_only(t: float, x: float, a: float) -> bool:
        return a == grad(x, wrt=t, independent=(x, t), preview=True)

    with pytest.raises(BiltDefinitionError, match="matching first-order grad"):
        Implementation(Oscillator, [partial_only, initial_x])


@equation
def parameter_sensitivity(k: float, U: float, p: float) -> bool:  # noqa: N803
    return p == grad(U, wrt=k, preview=True)


def test_unsupported_trajectory_parameter_sensitivity_is_not_a_partial() -> None:
    with (
        Implementation(Oscillator, [*ROWS, potential, parameter_sensitivity]),
        pytest.raises(BiltDefinitionError, match="state-dependent expression"),
    ):
        _ = Oscillator(t=tensor([0.0, 1.0], over=SAMPLE), k=4.0, x0=1.0, v0=0.0).x


@system
class AlgebraicTimeLaw(metaclass=Interface):
    t: float = field()
    a: float = field()


def test_coordinate_name_alone_does_not_select_an_ode() -> None:
    with Implementation(AlgebraicTimeLaw, [time_forcing]):
        assert AlgebraicTimeLaw(t=2.0).a == pytest.approx(4.0)


InverseTime = typing.Annotated[Quantity, TIME**-1]
Potential = typing.Annotated[Quantity, LENGTH**2 / TIME]


@system
class DimensionedDecay(metaclass=Interface):
    t: typing.Annotated[QuantityTensor, TIME] = field()
    x: typing.Annotated[QuantityTensor, LENGTH] = field()
    x0: Length = field()
    t0: Time = field()
    k: InverseTime = field()


@equation
def dimensioned_potential(x: Length, k: InverseTime, U: Potential) -> bool:  # noqa: N803
    return U == 0.5 * k * x**2


@equation
def dimensioned_gradient_rate(t: Time, x: Length, U: Potential) -> object:  # noqa: N803
    return grad(x, wrt=t, preview=True) == -grad(U, wrt=x, preview=True)


def test_mixed_gradients_keep_introduced_parameter_dimensions() -> None:
    times = np.linspace(0, 2, 9)
    with Implementation(DimensionedDecay, [dimensioned_potential, dimensioned_gradient_rate, start]):
        model = DimensionedDecay(
            t=tensor(times, over=SAMPLE, unit=second),
            t0=0.0 * second,
            x0=3.0 * meter,
            k=2.0 * second**-1,
        )
        assert model.x.unit == meter
        np.testing.assert_allclose(model.x.values, 3 * np.exp(-2 * times), atol=3e-8)


@equation
def rounded_initial_x(t: float, x: float, x0: float) -> bool:
    return x0 == at(x, wrt=t, where=0.1 + 0.2, preview=True)


@equation
def rounded_initial_v(t: float, v: float, v0: float) -> bool:
    return v0 == at(v, wrt=t, where=0.3, preview=True)


def test_equivalent_roundoff_in_initial_locations_and_output_grid() -> None:
    with Implementation(Oscillator, [position, acceleration, force, rounded_initial_x, rounded_initial_v]):
        model = Oscillator(t=tensor([0.3, 0.8], over=SAMPLE), k=1.0, x0=1.0, v0=0.0)
        np.testing.assert_allclose(model.x.values, np.cos([0.0, 0.5]), atol=3e-8)
        np.testing.assert_allclose(model.v.values, -np.sin([0.0, 0.5]), atol=3e-8)


def test_distinct_initial_locations_are_rejected_at_large_coordinate() -> None:
    from bilt._backend._python._ode import _same_coordinate  # noqa: PLC0415

    assert not _same_coordinate(1e12, 1e12 + 1.0)
    assert not _same_coordinate(1e-15, 2e-15)


@equation
def initial_value_from_parameter(x0: float, k: float) -> bool:
    return x0 == 2 * k


def test_initial_value_is_computed_from_upstream_equations() -> None:
    times = np.linspace(0.0, 1.0, 7)
    with Implementation(Oscillator, [nonlinear_rate, initial_x, initial_value_from_parameter]):
        model = Oscillator(t=tensor(times, over=SAMPLE), k=2.0)
        np.testing.assert_allclose(model.x.values, 4 / (1 + 8 * times), rtol=5e-8)


@equation
def right_endpoint(t: float, x: float, x0: float) -> bool:
    return x0 == at(x, wrt=t, where=1, preview=True)


def test_differential_declarations_preserve_point_conditions_and_rate_candidates() -> None:
    from bilt.core._structural_analysis._ode import DifferentialRegion  # noqa: PLC0415
    from bilt.core._symbolic_boundary import symbol_name  # noqa: PLC0415

    region = DifferentialRegion.extract([position, acceleration, initial_x, right_endpoint])
    assert region is not None
    assert region.coordinate == "t"
    assert [item.source for item in region.points] == [initial_x, right_endpoint]
    assert {symbol_name(node.args[0]) for node in region.rate_candidates} == {"x", "v"}
    # The generic representation retains the declarations, but the existing
    # evaluator must not silently interpret a BVP as an IVP.
    with pytest.raises(BiltDefinitionError, match="Duplicate initial condition"):
        Implementation(Oscillator, [position, acceleration, initial_x, right_endpoint])


@equation
def linked_endpoints(t: float, x: float) -> bool:
    return at(x, wrt=t, where=0, preview=True) == at(x, wrt=t, where=1, preview=True)


def test_differential_declarations_keep_both_points_of_one_equation() -> None:
    from bilt.core._structural_analysis._ode import DifferentialRegion  # noqa: PLC0415

    region = DifferentialRegion.extract([position, linked_endpoints])
    assert region is not None
    assert len(region.points) == 2  # noqa: PLR2004
    assert all(item.source is linked_endpoints for item in region.points)
    assert len({item.point for item in region.points}) == 2  # noqa: PLR2004
    with pytest.raises(BiltDefinitionError, match="initial condition must equate"):
        Implementation(Oscillator, [position, linked_endpoints])
