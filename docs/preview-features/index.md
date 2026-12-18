# Preview features

Try experimental capabilities before they become part of Bilt's stable API.
They are disabled by default and may change or be withdrawn. Preview features
can be included in ordinary releases; they are distinct from release candidates.

## What you can do

| Goal | Feature name | Guide |
| --- | --- | --- |
| Derive physical equations from energy or other relationships | `symbolic_differentiation` | [Symbolic differentiation](symbolic-derivatives.md) |
| Solve coupled scalar nonlinear equations | `nonlinear_solving` | [Nonlinear equation blocks](nonlinear-solving.md) |
| Integrate first-order initial-value problems | `ode_solves` | [ODE solves](ode-solves.md) |
| Model grids, networks and partially specified boundary conditions | `coordinate_connectivity` | [Spatial and network modelling](coordinate-connectivity.md) |
| Check mathematical properties of equations | `mathematical_verification` | [Verifying mathematical properties](property-declarations.md) |
| Assess numerical linear solutions | `mathematical_verification` | [Linear solve diagnostics](linear-solve-diagnostics.md) |
| Discover and prove conservation laws | `mathematical_verification` | [Verifying conservation laws](conservation-verification.md) |
| Identify or generate constitutive relationships | `mathematical_verification` | [Constitutive identification](constitutive-identification.md) |
| Reuse expectations from a physical theory | `mathematical_verification` | [Physical theories](physical-theories.md) |

The [energy-based elastic rod](verified-elastic-rod.md) combines the symbolic, coordinate and verification
features, from defining a model to verifying and solving it. The
[engineering verification demonstrators](engineering-verification.md) cover
scalar constitutive synthesis, sign checks and deliberately incorrect laws.
For the mathematics behind these checks, see the
[theory notes for engineers](verification-theory.md).

## Enable a feature

Use `preview=True` on APIs that accept it, or enable one or more feature names
with the `bilt.preview` context manager.

```python exec="off"
from bilt import equation, grad, preview

with preview("symbolic_differentiation"):

    @equation
    def slope(x: float, result: float) -> bool:
        return result == grad(x**2, wrt=x)
```

Enable symbolic operations when defining equations, and coordinate features
when constructing inputs or instances. Nested contexts combine enabled
features and restore the previous setting on exit. Missing opt-in or an
unknown feature name raises `bilt.errors.BiltPreviewError`.

## What preview means

The stable API is unchanged when previews are disabled. Opting in does not
establish physical correctness. Consult each guide for supported cases and
limitations.
