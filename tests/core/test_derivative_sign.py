"""Derivative properties require a sufficient sign certificate on the stated domain."""

from fractions import Fraction

import pytest

from bilt.core._derivative_sign import verify_derivative_sign
from bilt.core._mathematical_properties import Convexity, Monotonicity
from bilt.symbolic._expressions import Expr


def test_kinetic_energy_convex_for_nonnegative_mass() -> None:
    m, v = Expr.symbol("m"), Expr.symbol("v")
    expression = (0.5 * m * v**2).tree
    property_ = Convexity("e", ("v",), ("m",))
    assert verify_derivative_sign(expression, property_, {}).status == "unknown"
    result = verify_derivative_sign(expression, property_, {"m": "nonnegative"})
    assert result.status == "proven"
    assert result.derivative is not None
    assert result.derivative.coefficients == {("m",): Fraction(1)}


def test_monotonicity_depends_on_velocity_sign() -> None:
    v = Expr.symbol("v")
    expression = (v**2).tree
    increasing = Monotonicity("e", "v")
    decreasing = Monotonicity("e", "v", increasing=False)
    assert verify_derivative_sign(expression, increasing, {}).status == "unknown"
    assert verify_derivative_sign(expression, increasing, {"v": "nonnegative"}).status == "proven"
    assert verify_derivative_sign(expression, decreasing, {"v": "nonpositive"}).status == "proven"


def test_joint_convexity_is_unknown() -> None:
    x, y = Expr.symbol("x"), Expr.symbol("y")
    result = verify_derivative_sign((x**2 + y**2).tree, Convexity("e", ("x", "y")), {})
    assert result.status == "unknown"
    assert result.reason


def test_missing_coordinate_and_singular_expression_are_unknown() -> None:
    x, y = Expr.symbol("x"), Expr.symbol("y")
    assert verify_derivative_sign((x * y).tree, Monotonicity("e", "x"), {}).status == "unknown"
    assert verify_derivative_sign((1 / x).tree, Monotonicity("e", "x"), {}).status == "unknown"


def test_assumptions_cannot_refer_to_output() -> None:
    x = Expr.symbol("x")
    with pytest.raises(ValueError, match="independent coordinates"):
        verify_derivative_sign(x.tree, Monotonicity("e", "x"), {"e": "nonnegative"})
