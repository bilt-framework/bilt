# Preview features

Try experimental capabilities before they become part of Bilt's stable API.
They are disabled by default and may change or be withdrawn. Preview features
can be included in ordinary releases; they are distinct from release candidates.

## What you can do

| Goal | Feature name | Guide |
| --- | --- | --- |
| Derive physical equations from energy or other relationships | `symbolic_differentiation` | [Symbolic differentiation](symbolic-derivatives.md) |
| Model grids, networks and partially specified boundary conditions | `coordinate_connectivity` | [Spatial and network modelling](coordinate-connectivity.md) |
| Check mathematical properties of equations | `mathematical_verification` | [Verifying mathematical properties](property-declarations.md) |
| Discover and prove conservation laws | `mathematical_verification` | [Verifying conservation laws](conservation-verification.md) |
| Reuse expectations from a physical theory | `mathematical_verification` | [Physical theories](physical-theories.md) |

The [energy-based elastic rod](verified-elastic-rod.md) combines all three
features, from defining a model to verifying and solving it. The
[engineering verification demonstrators](engineering-verification.md) cover
scalar constitutive synthesis, sign checks and deliberately incorrect laws.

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

Enable symbolic operations when defining equations; enable coordinate inputs
when constructing the input or system instance. Either opt-in is sufficient
where both are supported.

Nested contexts combine their features and restore the previous setting on exit,
including on exceptions. An empty context enables nothing. Settings follow
Python's context-local (`ContextVar`) rules, not process-wide state.
Unknown feature names or use of a guarded API without opt-in raise
`bilt.errors.BiltPreviewError`.

## What preview means

The stable API is unchanged when previews are disabled. Opting in does not
establish physical correctness. Consult each guide for supported cases and
limitations.
