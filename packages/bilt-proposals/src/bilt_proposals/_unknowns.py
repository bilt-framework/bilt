"""Proposal: marking a port as unknown when constructing a system, with a starting guess.

Today a constructor argument either gives a port's value (the port is known) or is
omitted (the port is unknown, to be found from the equations). That is not enough in two
cases: when the equations have more than one solution (a circle and a line meet at two
points), and when the equations leave a port undetermined because an optimizer is to
choose it.

**`ContinuousUnknown(guess=...)` (constructor argument).** Passed in place of a value, it
marks the port as an unknown taking real values, which the request allows to be left
free:

    Rosenbrock(x=ContinuousUnknown(guess=-1.2 * UNITLESS), ..., value=Minimize())

- **A marked port may be free; an omitted port may not.** A port the request leaves out
  must be determined by the equations, as today. A port marked `ContinuousUnknown` may
  be determined by them too, or left free for an optimizer to choose (a decision
  variable, see `_objectives.py`). So a forgotten value is an error naming the port, not
  a silent decision variable, and `ContinuousUnknown()` with no guess is meaningful: it
  says the port may be free.
- **`guess`** is a starting point for whichever iterative method Bilt uses: a root solve,
  where it selects the root nearest to it, or an optimizer, where it is the start. It is
  a hint, not a guarantee.

**Bounds are inequalities, not arguments.** A bound on a port is an `@equation` returning
`<`, `<=`, `>` or `>=` (see `_inequalities.py`), in the model. A bound whose value varies
between requests is written against a port (`shipped_from <= supply`), and the request
gives that port's value. In the optimization examples every bound is part of the
problem's definition, so the model is its home; request-only bound arguments
(`lower=`, `upper=`) can be added later as shorthand if real use needs them.

**A guess is not an initial condition.** A guess is a starting point for an iterative
method; an initial condition is a known value at one point of a time axis, an equality.
Modelica merges the two (`start=` with `fixed=`), ModelingToolkit separates them. How
initial conditions are written is open, to settle when porting an initial value problem;
the preferred direction is to reuse tensors over a time axis, with a way of setting a
known value at one index (any index, so a problem can be posed from either end), every
other index unknown.

Root selection belongs to the request, not to the system: the same circle and line are
equally valid with either intersection, and a different request may want the other one.
So `ContinuousUnknown` changes no system, interface or implementation, only how one is
constructed.

**Continuous, so that a discrete sibling can follow.** Mixed-integer problems need
unknowns restricted to integers, such as a spring's coil count. Naming the continuous
case explicitly leaves room for a `DiscreteUnknown` beside it, rather than a flag on one
type that would change what `guess` means.

**Typing.** Eventually the constructor Bilt synthesizes for a system should accept a
`ContinuousUnknown[T]` wherever it accepts a `T`. Until then, `__new__` is annotated as
returning `typing.Any`, which type checkers treat as "this call does not produce a
`ContinuousUnknown`", so a `ContinuousUnknown` can be passed for any port.
"""

import typing

from bilt_proposals._errors import not_implemented

if typing.TYPE_CHECKING:
    from bilt import Quantity, QuantityTensor, Tensor


class ContinuousUnknown[T: float | Quantity | Tensor | QuantityTensor]:
    """An unknown port taking real values, which may be left free, with an optional starting guess."""

    guess: T | None

    def __new__(cls, *, guess: T | None = None) -> typing.Any:  # noqa: ANN401
        """Mark a constructor argument's port as unknown, optionally with a starting guess."""
        del cls, guess
        not_implemented("ContinuousUnknown")
