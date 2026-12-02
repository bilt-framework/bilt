"""Hock and Schittkowski's problem 71: bounds, an inequality, an equality and an objective.

    minimize    x1 x4 (x1 + x2 + x3) + x3
    subject to  x1 x2 x3 x4 >= 25
                x1^2 + x2^2 + x3^2 + x4^2 = 40
                1 <= xi <= 5

The tutorial problem of IPOPT. Every constraint, bounds included, is an `@equation`, and
the only thing a request adds is where to start and what to minimize.
"""

from bilt_proposals import equation

from bilt import Implementation, Interface, Number, field, system


@system
class HS071(metaclass=Interface):
    """Problem 71's four variables and its objective."""

    x1: Number = field()
    x2: Number = field()
    x3: Number = field()
    x4: Number = field()
    objective: Number = field()


@equation
def objective_is_hs071_objective(x1: float, x2: float, x3: float, x4: float, objective: float) -> bool:
    """`objective` is problem 71's objective function."""
    return objective == x1 * x4 * (x1 + x2 + x3) + x3


@equation
def product_is_at_least_25(x1: float, x2: float, x3: float, x4: float) -> bool:
    """The variables' product is at least 25."""
    return x1 * x2 * x3 * x4 >= 25.0


@equation
def sum_of_squares_is_40(x1: float, x2: float, x3: float, x4: float) -> bool:
    """The variables' squares sum to 40."""
    return x1**2 + x2**2 + x3**2 + x4**2 == 40.0


@equation
def x1_is_between_1_and_5(x1: float) -> bool:
    """`x1` lies in [1, 5]."""
    return 1.0 <= x1 <= 5.0


@equation
def x2_is_between_1_and_5(x2: float) -> bool:
    """`x2` lies in [1, 5]."""
    return 1.0 <= x2 <= 5.0


@equation
def x3_is_between_1_and_5(x3: float) -> bool:
    """`x3` lies in [1, 5]."""
    return 1.0 <= x3 <= 5.0


@equation
def x4_is_between_1_and_5(x4: float) -> bool:
    """`x4` lies in [1, 5]."""
    return 1.0 <= x4 <= 5.0


constrained_hs071 = Implementation(
    HS071,
    [
        objective_is_hs071_objective,
        product_is_at_least_25,
        sum_of_squares_is_40,
        x1_is_between_1_and_5,
        x2_is_between_1_and_5,
        x3_is_between_1_and_5,
        x4_is_between_1_and_5,
    ],
)
