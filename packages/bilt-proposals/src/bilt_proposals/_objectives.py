"""Proposal: asking for a port to be as small, or as large, as possible.

A request already says what it knows about each port: a value, nothing, or a
`ContinuousUnknown` (see `_unknowns.py`). This proposal adds one more thing a request can
say: that a port is to be minimized or maximized.

    problem = Rosenbrock(
        x=ContinuousUnknown(guess=-1.2 * UNITLESS),
        y=ContinuousUnknown(guess=1.0 * UNITLESS),
        a=1.0 * UNITLESS,
        b=100.0 * UNITLESS,
        value=Minimize(),
    )
    with two_dimensional_rosenbrock:
        problem.x  # 1.0

**`Minimize()` and `Maximize()` (constructor arguments).** Passed in place of a value,
they make the port the objective. Evaluation stays lazy: there is no `minimize(problem,
...)` call, and reading any port of the request returns its value at the optimum.

- **The objective belongs to the request, not the model.** The same `Rosenbrock` is
  evaluated (every input known), minimized, or solved for the point where `value` takes
  a given value, by changing only the request.
- **The objective is a port.** An expression to optimize is given a port in the model
  (HS071's `objective`, the spring's `mass`). A child's port is reached by constructing
  the child, as for any other request: `spring=HelicalSpring(mass=Minimize())`. A
  function such as `minimize(problem, Rosenbrock.value)` could not do that, since a
  class-level port is a `property` with no path through groups.
- **Decision variables are marked.** The ports the optimizer chooses are exactly those
  the request marks with `ContinuousUnknown` and the equations leave undetermined. A port
  left out of the request must still be determined by the equations, so a forgotten
  value is an error naming that port, not a silent extra decision variable.
- **Constraints are equations.** Equalities are `==` equations or known values;
  inequalities, bounds on decision variables included, are `@equation`s returning `<`,
  `<=`, `>` or `>=` (see `_inequalities.py`).
- **A local optimum.** Like a solve, which returns a single root, an optimization returns
  a single local optimum; guesses steer it.

**Errors.** `Minimize()` on a port the request gives a value, or the equations
determine whatever the decision variables are (nothing to choose); on a tensor-valued
port; or on more than one port in a request (multi-objective optimization is out of
scope).

**Deferred: a tensor objective is a sweep.** The intended long-term meaning of
`Minimize()` on a tensor port is one independent optimization per element, as for any
other pointwise relation: supply over a `scenario` makes a transportation problem's
`total_cost` a tensor over `scenario`, and each scenario gets its own plan. It is valid
only along dimensions no constraint couples (a reduction over `scenario` would make the
elements one problem with many objectives). Until then it is an error; an `xfail` test
in `tests/logistics/test_transportation.py` shows the intended result.

**Unknown tensors take their shape from the model.** A `ContinuousUnknown()` for a tensor
port needs no guess: the field's minimum domain (`Annotated[QuantityTensor, MASS,
Domain((plant, customer))]`) gives its dimensions, and the request's data their extents.
A guess, if given, is checked against the field's domain like a value.

**Open.** Where solver status, Lagrange multipliers and active constraints are reported
(the explanation of a result?), and how a solver and its options are chosen (in the `with`
statement, like an implementation?).

**Naming.** US spellings, as in SciPy and most numerical libraries.
"""

import typing

from bilt_proposals._errors import not_implemented


class Minimize:
    """The port to make as small as possible."""

    def __new__(cls) -> typing.Any:  # noqa: ANN401
        """Mark a constructor argument's port as the objective to minimize."""
        del cls
        not_implemented("Minimize")


class Maximize:
    """The port to make as large as possible."""

    def __new__(cls) -> typing.Any:  # noqa: ANN401
        """Mark a constructor argument's port as the objective to maximize."""
        del cls
        not_implemented("Maximize")
