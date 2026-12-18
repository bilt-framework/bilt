# Nonlinear equation blocks

The `nonlinear_solving` preview enables numerical root solving for coupled
scalar arithmetic equations on the Python backend. Install Bilt with the
`nonlinear` extra (using the same version and package index as your existing
installation) to make SciPy available.

Bilt still determines the unknowns and their dependencies from the supplied
inputs and relationships. Linear blocks continue to use direct linear solves.
When affine extraction fails for an eligible coupled block, Bilt compiles the
original equalities as residual functions and solves the unknowns together.

## Initial guesses

A pair of unknowns with a specified product and difference has two possible
real solutions. Supply starting values separately from known model inputs:

```python exec="on" source="above"
from bilt import (
    Implementation,
    Interface,
    equation,
    field,
    solve_options,
    preview,
    system,
)


@system
class Pair(metaclass=Interface):
    x: float = field()
    y: float = field()
    product: float = field()
    difference: float = field()


@equation
def product_relation(x: float, y: float, product: float) -> bool:
    return x * y == product


@equation
def difference_relation(x: float, y: float, difference: float) -> bool:
    return x - y == difference


model = Implementation(Pair, [product_relation, difference_relation])
with preview("nonlinear_solving"), model:
    with solve_options(initial_guesses={"x": 2.8, "y": 1.8}):
        positive = Pair(product=6.0, difference=1.0)
        print(positive.x, positive.y)

    with solve_options(initial_guesses={"x": -2.0, "y": -3.0}):
        negative = Pair(product=6.0, difference=1.0)
        print(negative.x, negative.y)
```

Guesses are a mapping of port names to finite real scalar values. Supply a
guess for each unknown of a numerical block. For a quantity port use a quantity
with compatible units (for example, `{"length": 25 * centimeter}`); Bilt
checks the dimensionality and converts to coherent units. Guess values are not
constraints, known inputs or initial conditions for a differential equation.
Unused keys do not participate in planning.

## Planning and initial guesses

The preview is enabled independently of the numerical starting values.
Bilt first searches for an ordinary explicit or linear execution route.
Only if that search fails does it try a supported local nonlinear block.
Consequently a directly computable output does not require guesses, even when
nonlinear solving is enabled.

A structurally valid nonlinear block without starting values, including when
no solve-options context has been entered, raises
`BiltMissingInitialGuessesError`. Its `unknowns`, `equations` and `missing`
attributes identify the block and the values that need to be supplied.

Supply guesses for each unknown in the numerical block, using its port name.
Quantity guesses must have compatible units and are converted to coherent
units. Guesses are read during execution, not captured in compiled plans or
treated as supplied inputs. No default numerical guesses are invented.
Nested solve-options scopes restore the outer guesses on exit. Use a fresh
system instance when selecting a different root, since evaluated instance
values are cached.

## Error contract

| Error | Meaning |
| --- | --- |
| `BiltAnalysisError` | No structurally valid or supported computational route exists. |
| `BiltMissingInitialGuessesError` | A valid nonlinear block lacks starting values. |
| `BiltInvalidInitialGuessesError` | A guess is not a finite real scalar with compatible units. |
| `BiltUnsupportedSolveError` | The selected backend or installation lacks the numerical solve capability. |
| `BiltNonlinearConvergenceError` | No finite residual-checked root was obtained. |

The four numerical errors derive from `BiltNonlinearSolveError`.
Import them from `bilt.errors`.

## Scope and numerical contract

- Square coupled scalar primitive arithmetic equations within the evaluated
  implementation. Nonlinear feedback spanning subsystems, nonlinear tensor
  blocks and transform feedback are not supported in this increment.
- The Python backend uses SciPy's hybrid root method with numerical
  derivatives and fixed residual scaling. Each original equality must
  independently satisfy a residual check at the returned candidate: the
  absolute difference divided by the maximum of one and the magnitudes of
  the original equality sides must not exceed `1e-8` in coherent units.
- The result is a local numerical root, not a proof of uniqueness, global
  convergence or physical admissibility. Different starting values may
  select different roots.
- This scope does not yet include analytic Jacobians, user-configurable
  scaling, bounds, tolerances, or nonlinear JAX execution. Initial guesses
  for algebraic equations are distinct from differential-equation initial
  conditions.
