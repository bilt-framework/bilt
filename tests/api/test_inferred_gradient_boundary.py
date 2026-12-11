"""Infer independent variables from original evaluation inputs, not intermediates."""

import typing

import pytest

from bilt import JAX_BACKEND, PYTHON_BACKEND, Implementation, Interface, equation, field, grad, system
from bilt.errors import BiltDefinitionError
from bilt.symbolic._differential import is_automatic_gradient

if typing.TYPE_CHECKING:
    from bilt._backend._base_backend import Backend


@system
class Particle(metaclass=Interface):
    v: float = field()
    m: float = field()
    m0: float = field()
    k: float = field()
    energy: float = field()
    sensitivity: float = field()


@equation
def mass_law(m: float, v: float, m0: float, k: float) -> bool:
    return m == m0 + k * v


@equation
def energy_law(energy: float, m: float, v: float) -> bool:
    return energy == 0.5 * m * v**2


@equation
def sensitivity_law(sensitivity: float, energy: float, v: float) -> bool:
    return sensitivity == grad(energy, wrt=v, preview=True)


@pytest.mark.parametrize("backend", (PYTHON_BACKEND, JAX_BACKEND), ids=("python", "jax"))
def test_same_implementation_infers_distinct_boundaries(backend: Backend) -> None:
    implementation = Implementation(Particle, [mass_law, energy_law, sensitivity_law])
    with backend, implementation:
        variable = Particle(v=10.0, m0=100.0, k=2.0)
        assert variable.m == pytest.approx(120.0)
        assert variable.energy == pytest.approx(6000.0)
        assert variable.sensitivity == pytest.approx(1300.0)
        fixed = Particle(v=10.0, m=120.0)
        assert fixed.sensitivity == pytest.approx(1200.0)
        # Return to the first input signature, with different values.
        assert Particle(v=5.0, m0=100.0, k=2.0).sensitivity == pytest.approx(575.0)


def test_automatic_gradient_is_preserved_during_tracing() -> None:
    assert is_automatic_gradient(sensitivity_law.__bilt_equation_tree__.right)


@equation
def explicit_expression(sensitivity: float, m: float, v: float) -> bool:
    return sensitivity == grad(0.5 * m * v**2, wrt=v, preview=True)


def test_selector_occurrence_does_not_hide_indirect_dependencies() -> None:
    with Implementation(Particle, [mass_law, energy_law, explicit_expression]):
        assert Particle(v=10.0, m0=100.0, k=2.0).sensitivity == pytest.approx(1300.0)


@equation
def fixed_mass(sensitivity: float, energy: float, m: float, v: float) -> bool:
    return sensitivity == grad(energy, wrt=v, independent=(m, v), preview=True)


def test_explicit_boundary_overrides_model_inputs() -> None:
    with Implementation(Particle, [mass_law, energy_law, fixed_mass]):
        assert Particle(v=10.0, m0=100.0, k=2.0).sensitivity == pytest.approx(1200.0)


def test_automatic_selector_must_be_a_supplied_input() -> None:
    with (
        Implementation(Particle, [mass_law, energy_law, sensitivity_law]),
        pytest.raises(BiltDefinitionError, match="supplied independent input"),
    ):
        _ = Particle(m=120.0, energy=6000.0).sensitivity
