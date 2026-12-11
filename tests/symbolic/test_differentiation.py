from fractions import Fraction

import pytest

from bilt.core._dimensional_analysis import dimensionality_of
from bilt.errors import BiltSymbolicError
from bilt.symbolic._algebra._expr_ops import add, divide, multiply_many, negate, subtract
from bilt.symbolic._atoms import MUL, POW, FloatType, IntType
from bilt.symbolic._differentiation import jvp_tree
from bilt.symbolic._expressions import as_tree, symbol_expr
from bilt.symbolic._tree import Tree, float_tree, int_tree, quantity_tree, symbol_tree
from bilt.units.dimensions import ENERGY, LENGTH, MASS, POWER, TIME


def test_constants_and_independent_symbols_have_integer_zero_tangent() -> None:
    x = symbol_tree("x")
    for expression in (int_tree(7), float_tree(0.5), quantity_tree(2.0, MASS, absolute=False), symbol_tree("y")):
        assert jvp_tree(expression, {"x": int_tree(1)}) is int_tree(0)
    assert jvp_tree(x, {"x": int_tree(1)}) is int_tree(1)
    assert jvp_tree(x, {}) is int_tree(0)


def test_directional_derivative_uses_simultaneous_symbolic_seeds() -> None:
    x, y = symbol_expr("x"), symbol_expr("y")
    expression = as_tree(x * y + x)
    derivative = jvp_tree(expression, {"x": y.rep, "y": x.rep})
    expected = add(add(as_tree(y * y), as_tree(x * x)), y.rep)
    assert derivative is expected


def test_product_rule_preserves_each_occurrence() -> None:
    x, y = symbol_expr("x"), symbol_expr("y")
    expression = Tree(MUL, (x.rep, y.rep, x.rep))
    derivative = jvp_tree(expression, {"x": int_tree(1)})
    expected = add(as_tree(y * x), as_tree(x * y))
    assert derivative is expected


def test_integer_power_rules_and_higher_derivatives() -> None:
    x = symbol_expr("x")
    seed = {"x": int_tree(1)}
    assert jvp_tree(as_tree(x**0), seed) is int_tree(0)
    assert jvp_tree(as_tree(x**1), seed) is int_tree(1)
    assert jvp_tree(as_tree(x**2), seed) is as_tree(2 * x)
    assert jvp_tree(as_tree(x**-2), seed) is as_tree(-2 * x**-3)
    first = jvp_tree(as_tree(x**3), seed)
    assert first is as_tree(3 * x**2)
    second = jvp_tree(first, seed)
    assert second is multiply_many((int_tree(3), int_tree(2), x.rep))
    third = jvp_tree(second, seed)
    assert third is Tree(MUL, (int_tree(3), int_tree(2)))
    assert jvp_tree(third, seed) is int_tree(0)


def test_quotient_and_negation() -> None:
    x, y = symbol_expr("x"), symbol_expr("y")
    expression = as_tree(-x / y)
    derivative = jvp_tree(expression, {"y": int_tree(1)})
    reciprocal_tangent = divide(negate(int_tree(1)), as_tree(y**2))
    assert derivative is multiply_many((as_tree(-x), reciprocal_tangent))


def test_kinetic_energy_coefficients_and_dimensions() -> None:
    m, v = symbol_expr("m"), symbol_expr("v")
    correct = jvp_tree(as_tree(0.5 * m * v**2), {"v": int_tree(1)})
    incorrect = jvp_tree(as_tree(m * v**2), {"v": int_tree(1)})
    assert correct is multiply_many((float_tree(0.5), m.rep, int_tree(2), v.rep))
    assert incorrect is multiply_many((m.rep, int_tree(2), v.rep))
    # Inspect the generated monomial without evaluating it numerically.
    coefficients = [
        Fraction(str(factor.head.value)) for factor in correct.args if factor.head.atom_type in (IntType, FloatType)
    ]
    assert coefficients == [Fraction(1, 2), Fraction(2)]
    assert coefficients[0] * coefficients[1] == Fraction(1)
    dimensions = {"m": MASS, "v": LENGTH / TIME}
    assert dimensionality_of(correct, dimensions) is MASS * LENGTH / TIME
    assert dimensionality_of(incorrect, dimensions) is MASS * LENGTH / TIME


def test_directional_derivative_of_energy_residual_has_power_dimension() -> None:
    energy, mass, velocity = (symbol_tree(name) for name in ("energy", "mass", "velocity"))
    power, acceleration = (symbol_tree(name) for name in ("power", "acceleration"))
    residual = subtract(energy, multiply_many((float_tree(0.5), mass, Tree(POW, (velocity, int_tree(2))))))
    tangent = jvp_tree(residual, {"energy": power, "velocity": acceleration})
    expected = subtract(power, multiply_many((float_tree(0.5), mass, int_tree(2), velocity, acceleration)))
    assert tangent is expected
    dimensions = {
        "energy": ENERGY,
        "mass": MASS,
        "velocity": LENGTH / TIME,
        "power": POWER,
        "acceleration": LENGTH / TIME**2,
    }
    assert dimensionality_of(tangent, dimensions) is POWER


@pytest.mark.parametrize("exponent", (float_tree(0.5), float_tree(2.0), symbol_tree("y")))
def test_non_integer_or_variable_power_is_rejected(exponent: Tree) -> None:
    with pytest.raises(BiltSymbolicError, match="integer literal exponents"):
        jvp_tree(Tree(POW, (symbol_tree("x"), exponent)), {"x": int_tree(1)})


def test_relation_must_be_converted_to_residual() -> None:
    x, y = symbol_expr("x"), symbol_expr("y")
    with pytest.raises(BiltSymbolicError, match="Unsupported differentiable operation"):
        jvp_tree(x == y, {"x": int_tree(1)})
    assert jvp_tree(subtract(x.rep, y.rep), {"x": int_tree(1)}) is int_tree(1)
