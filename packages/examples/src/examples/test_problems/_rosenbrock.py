"""Rosenbrock's function, the standard test of unconstrained optimization.

    value = (a - x)^2 + b (y - x^2)^2

With the usual a = 1 and b = 100, its minimum, 0 at (1, 1), lies in a long, curved,
flat-bottomed valley that is easy to find and hard to follow to the end.
"""

from bilt import Implementation, Interface, Number, equation, field, system


@system
class Rosenbrock(metaclass=Interface):
    """Rosenbrock's function of `x` and `y`, with parameters `a` and `b`."""

    x: Number = field()
    y: Number = field()
    a: Number = field()
    b: Number = field()
    value: Number = field()


@equation
def value_is_rosenbrock_function(x: float, y: float, a: float, b: float, value: float) -> bool:
    """`value` is Rosenbrock's function of `x` and `y`."""
    return value == (a - x) ** 2 + b * (y - x**2) ** 2


two_dimensional_rosenbrock = Implementation(Rosenbrock, [value_is_rosenbrock_function])
