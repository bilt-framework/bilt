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
Only if that search fails does it try a supported nonlinear block, using the
same local or expanded primitive planning paths as linear blocks.
Consequently a directly computable output does not require guesses, even when
nonlinear solving is enabled.

A structurally valid nonlinear block without starting values, including when
no solve-options context has been entered, raises
`BiltMissingInitialGuessesError`. Its `unknowns`, `equations` and `missing`
attributes identify the block and the values that need to be supplied.

Supply guesses for each unknown in the numerical block, using its port name relative to the evaluated model root, e.g.
`"inner.x"` for a child port. A bare leaf name is never substituted for a
qualified port.
Quantity guesses must have compatible units and are converted to coherent
units. Guesses are read during execution, not captured in compiled plans or
treated as supplied inputs. No default numerical guesses are invented.
Nested solve-options scopes restore the outer guesses on exit. Use a fresh
system instance when selecting a different root, since evaluated instance
values are cached.

## Numerical controls

The same scoped API accepts optional numerical controls:

```python exec="off"
with preview("nonlinear_solving"), model:
    with solve_options(
        initial_guesses={"x": 2.8, "y": 1.8},
        variable_scales={"x": 3.0, "y": 2.0},
        bounds={"x": (0.0, None), "y": (0.0, None)},
        rtol=1e-8,
        atol=1e-10,
        max_evaluations=100,
    ):
        pair = Pair(product=6.0, difference=1.0)
        print(pair.x)
```

| Option | Meaning |
| --- | --- |
| `variable_scales` | Positive characteristic magnitudes in the units of the corresponding ports. If none are supplied, the solver adapts its variable scales using the Jacobian; when explicit scales apply to a block, omitted scales default to the absolute starting magnitude (or one at zero). |
| `bounds` | Lower and upper limits for each unknown. Use `None` for an unbounded endpoint. Bounds must be ordered and contain the initial guess. |
| `rtol` | Positive, finite relative tolerance for each original equality (default `1e-8`). |
| `atol` | Positive, finite absolute residual tolerance in coherent units (default `1e-10`), applied independently to each equality. |
| `max_evaluations` | Positive integer limit on the solver's function evaluations, or `None` for the numerical library default. Numerical differentiation evaluations may not count towards this limit. |

These controls are runtime options, not additional model equations. Bounds
constrain the numerical search, rather than prove physical admissibility.
Use the same qualified keys and compatible units for guesses, scales and
bounds. A nested options context replaces the outer options until exit.

## Error contract

| Error | Meaning |
| --- | --- |
| `BiltAnalysisError` | No structurally valid or supported computational route exists. |
| `BiltMissingInitialGuessesError` | A valid nonlinear block lacks starting values. |
| `BiltInvalidInitialGuessesError` | A guess is not a finite real scalar with compatible units, or lies outside specified bounds. |
| `BiltUnsupportedSolveError` | The selected backend or installation lacks the numerical solve capability. |
| `BiltNonlinearConvergenceError` | No finite residual-checked root was obtained. |

The four numerical errors derive from `BiltNonlinearSolveError`. Invalid
scales and bounds also raise this base error. Invalid global tolerance or
evaluation-limit settings raise `ValueError` when entering the context.
Import them from `bilt.errors`.

## Scope and numerical contract

- Square coupled scalar primitive arithmetic equations within an implementation
  or across subsystem boundaries in the structurally validated expanded scope.
  Nonlinear tensor blocks, transform feedback and general implicit singleton
  isolation remain unsupported.
- The Python backend uses SciPy trust-region least squares. Equation row scales
  derive from the magnitudes of the original equality sides at the starting
  point (one if both are zero). Variable scales can adapt using the Jacobian or
  be supplied explicitly. Analytic Jacobians reuse Bilt's symbolic directional
  differentiation; unsupported symbolic derivatives or non-finite initial
  derivatives fall back to numerical differentiation.
- The solver independently checks each original equality at the final candidate:
  the absolute difference must not exceed `atol + rtol * max(abs(left), abs(right))`
  in coherent units. A numerical library success flag alone is not enough, and
  a candidate satisfying this contract may be accepted at the evaluation limit.
- The result is a local numerical root, not a proof of uniqueness, global
  convergence or physical admissibility. Different starting values may
  select different roots. Numerical JAX execution remains unsupported.
- Initial guesses for algebraic equations are distinct from differential-equation
  initial conditions.
