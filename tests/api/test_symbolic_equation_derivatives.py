"""Preview differentiation integrated with symbolic equations and ordinary evaluation."""

import typing

import pytest

from bilt import (
    JAX_BACKEND,
    PYTHON_BACKEND,
    Implementation,
    Interface,
    equation,
    field,
    grad,
    hessian,
    jacobian,
    preview,
    system,
)
from bilt.core._to_ast import tree_to_functiondef
from bilt.errors import BiltPreviewError, BiltSymbolicError
from bilt.symbolic._expressions import symbol_expr, tensor_symbol_expr
from bilt.units import Quantity
from bilt.units.dimensions import LENGTH, MASS, TIME
from bilt.units.units import kilogram, meter, second

if typing.TYPE_CHECKING:
    from bilt._backend._base_backend import Backend


@system
class Polynomial(metaclass=Interface):
    x: float = field()
    y: float = field()
    slope: float = field()
    other_slope: float = field()
    mixed: float = field()
    diagonal: float = field()


@equation
def scalar_gradient(x: float, y: float, slope: float) -> bool:
    return slope == grad(x**3 + x * y + y**2, wrt=x, preview=True)


@equation
def tuple_gradient(x: float, y: float, other_slope: float) -> bool:
    return other_slope == grad(x**3 + x * y + y**2, wrt=(x, y), preview=True)[1]


@equation
def mixed_second_derivative(x: float, y: float, mixed: float) -> bool:
    return mixed == grad(grad(x**3 + x * y + y**2, wrt=x, preview=True), wrt=y, preview=True)


@equation
def diagonal_second_derivative(x: float, y: float, diagonal: float) -> bool:
    return diagonal == grad(grad(x**3 + x * y + y**2, wrt=x, preview=True), wrt=x, preview=True)


@pytest.mark.parametrize("backend", (PYTHON_BACKEND, JAX_BACKEND), ids=("python", "jax"))
def test_symbolic_derivatives_inside_equations(backend: Backend) -> None:
    implementation = Implementation(
        Polynomial, [scalar_gradient, tuple_gradient, mixed_second_derivative, diagonal_second_derivative]
    )
    with backend, implementation:
        model = Polynomial(x=2.0, y=3.0)
        assert model.slope == pytest.approx(15.0)
        assert model.other_slope == pytest.approx(8.0)
        assert model.mixed == pytest.approx(1.0)
        assert model.diagonal == pytest.approx(12.0)


@pytest.mark.parametrize("backend", (PYTHON_BACKEND, JAX_BACKEND), ids=("python", "jax"))
def test_full_symbolic_matrices(backend: Backend) -> None:
    x = symbol_expr("x")
    y = symbol_expr("y")
    matrix = jacobian((x**2 + y, x * y), wrt=(x, y), preview=True)
    curvature = hessian(x**3 + x * y + y**2, wrt=(x, y), preview=True)

    expected_size = len((x, y))
    assert len(matrix) == len(curvature) == expected_size
    assert all(len(row) == expected_size for row in (*matrix, *curvature))
    for name, values, expected in (
        ("jacobian", matrix, ((4.0, 1.0), (3.0, 2.0))),
        ("hessian", curvature, ((12.0, 1.0), (1.0, 2.0))),
    ):
        for i, row in enumerate(values):
            for j, entry in enumerate(row):
                compiled = backend.transpile(
                    tree_to_functiondef(entry.tree, name=f"{name}_{i}_{j}", parameter_order=("x", "y"))
                )
                assert compiled.evaluate({"x": 2.0, "y": 3.0}) == pytest.approx(expected[i][j])


Mass = typing.Annotated[Quantity, MASS]
Velocity = typing.Annotated[Quantity, LENGTH / TIME]
Momentum = typing.Annotated[Quantity, MASS * LENGTH / TIME]


@system
class Particle(metaclass=Interface):
    mass: Mass = field()
    velocity: Velocity = field()
    momentum: Momentum = field()


with preview("symbolic_differentiation"):

    @equation
    def momentum(mass: Mass, velocity: Velocity, momentum: Momentum) -> bool:
        return momentum == grad(0.5 * mass * velocity**2, wrt=velocity, independent=(mass, velocity))


@pytest.mark.parametrize("backend", (PYTHON_BACKEND, JAX_BACKEND), ids=("python", "jax"))
def test_unit_bearing_gradient_is_acausal_outside_preview_context(backend: Backend) -> None:
    mass = 2.0 * kilogram
    velocity = 3.0 * meter / second
    expected_momentum = 6.0 * kilogram * meter / second
    with backend, Implementation(Particle, [momentum]):
        assert Particle(mass=mass, velocity=velocity).momentum == expected_momentum
        assert Particle(mass=mass, momentum=expected_momentum).velocity == velocity


def test_all_public_apis_require_opt_in_and_context_restores() -> None:
    x = symbol_expr("x")
    with pytest.raises(BiltPreviewError, match="symbolic_differentiation"):
        grad(x**2, wrt=x)
    with pytest.raises(BiltPreviewError, match="symbolic_differentiation"):
        jacobian((x**2,), wrt=(x,))
    with pytest.raises(BiltPreviewError, match="symbolic_differentiation"):
        hessian(x**2, wrt=(x,))
    with preview("symbolic_differentiation"):
        assert grad(x**2, wrt=x).structurally_equal(grad(x**2, wrt=x, preview=True))
        assert jacobian((x**2,), wrt=(x,))[0][0].structurally_equal(grad(x**2, wrt=x))
        assert hessian(x**2, wrt=(x,))[0][0].structurally_equal(grad(grad(x**2, wrt=x), wrt=x))
    with pytest.raises(BiltPreviewError, match="symbolic_differentiation"):
        grad(x**2, wrt=x)


def test_rejects_invalid_selectors_and_outputs() -> None:
    x = symbol_expr("x")
    with pytest.raises(TypeError, match="symbolic equation parameter"):
        grad(x**2, wrt=x + 1, preview=True)
    with pytest.raises(TypeError, match="symbolic equation parameter"):
        grad(3.0, wrt=2.0, preview=True)
    with pytest.raises(ValueError, match="at least one"):
        grad(x**2, wrt=(), preview=True)
    with pytest.raises(ValueError, match="duplicate"):
        hessian(x**2, wrt=(x, x), preview=True)
    with pytest.raises(ValueError, match="non-empty"):
        jacobian((), wrt=(x,), preview=True)


def test_local_expression_does_not_infer_other_equations() -> None:
    x = symbol_expr("x")
    y = symbol_expr("y")
    assert grad(y, wrt=x, preview=True).tree.head.value == 0


def test_unsupported_expressions_are_not_silently_differentiated() -> None:
    x = symbol_expr("x")
    tensor_value = tensor_symbol_expr("tensor")
    with pytest.raises(BiltSymbolicError, match="integer literal exponents"):
        grad(x**0.5, wrt=x, preview=True)
    with pytest.raises(TypeError, match="symbolic equation parameter"):
        grad(x**2, wrt=tensor_value, preview=True)
    with pytest.raises(TypeError, match="Explicit tensor expressions"):
        grad(tensor_value**2, wrt=x, preview=True)
