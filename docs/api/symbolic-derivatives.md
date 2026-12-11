# Symbolic differentiation (preview)

Import `grad`, `jacobian` and `hessian` from `bilt`.
These are [preview features](preview.md), enabled individually with
`preview=True` or together by the `symbolic_differentiation` context.

They construct symbolic expressions, without numerical finite differences.
Inside equations, `grad` can infer dependencies through ordinary equations
from the supplied input boundary; standalone symbolic calls and the current
`jacobian` and `hessian` helpers remain local expression operations.

## Derivatives in acausal equations

For kinetic energy at fixed mass, the derivative with respect to velocity
is momentum. Bilt can use the resulting expression as an ordinary equation,
including its supported inverse calculations.

```python exec="on" source="above"
from typing import Annotated

from bilt import Implementation, Interface, Quantity, equation, field, grad, system
from bilt.units import kilogram, meter, second
from bilt.units.dimensions import LENGTH, MASS, TIME

Mass = Annotated[Quantity, MASS]
Velocity = Annotated[Quantity, LENGTH / TIME]
Momentum = Annotated[Quantity, MASS * LENGTH / TIME]


@system
class Particle(metaclass=Interface):
    mass: Mass = field()
    velocity: Velocity = field()
    momentum: Momentum = field()


@equation
def momentum(mass: Mass, velocity: Velocity, momentum: Momentum) -> bool:
    return momentum == grad(0.5 * mass * velocity**2, wrt=velocity, independent=(mass, velocity), preview=True)


with Implementation(Particle, [momentum]):
    assert Particle(mass=2.0 * kilogram, velocity=3.0 * meter / second).momentum == 6.0 * kilogram * meter / second
    assert Particle(mass=2.0 * kilogram, momentum=6.0 * kilogram * meter / second).velocity == 3.0 * meter / second
```

The alternative opt-in is `with preview("symbolic_differentiation"):`
around the equation definition, not around the later model evaluation.
An already traced equation does not need the preview context to execute.

## API and ordering

| Call | Result |
| --- | --- |
| `grad(expression, wrt=x, preview=True)` | One symbolic partial derivative. |
| `grad(expression, wrt=(x, y), preview=True)` | Tuple of partials in selector order. |
| `jacobian((f, g), wrt=(x, y), preview=True)` | Nested tuples, rows by expression and columns by selector. |
| `hessian(f, wrt=(x, y), preview=True)` | Nested tuples of second partials, rows and columns in selector order. |

Select a symbolic equation parameter, not a value or an arbitrary expression.
Tuples must be non-empty and selectors must not repeat. Matrices are tuples
of symbolic expressions, not named-axis tensors. Use an individual entry
in an equation. Higher derivatives can be constructed by nesting calls.

```python exec="off"
@equation
def curvature(x: float, y: float, result: float) -> bool:
    return result == hessian(x**3 + x * y + y**2, wrt=(x, y), preview=True)[0][0]
```

## Deferred model derivatives

An explicit `independent` tuple on `grad` records a model-dependent partial
rather than assuming all other symbols in the local expression are independent.
For example, `grad(energy, wrt=velocity, independent=(mass, velocity), preview=True)`
means the derivative with respect to velocity at fixed mass. The tuple must
contain every selector and have unique symbolic parameters. Without it, a
`grad` inside an equation automatically uses the original supplied model
inputs, and the selector must be one of those inputs.

Fixed-boundary derivatives in an otherwise fixed implementation resolve at
construction. Automatic derivatives resolve per evaluation request, before
ordinary numerical planning. For example, replace the momentum equation in
the first example with two equations (also declare `energy: Energy` on the
interface):

```python exec="off"
@equation
def energy_law(energy: Energy, mass: Mass, velocity: Velocity) -> bool:
    return energy == 0.5 * mass * velocity**2


@equation
def momentum_law(momentum: Momentum, energy: Energy, mass: Mass, velocity: Velocity) -> bool:
    return momentum == grad(energy, wrt=velocity, independent=(mass, velocity), preview=True)
```

Here `Energy = Annotated[Quantity, ENERGY]`. Include both equations in the
implementation. Bilt uses structural validation and matching with the declared
independent variables as the boundary, isolates the required ordinary equations,
expands their expressions and applies symbolic differentiation. The original
equations remain simultaneous constraints. The resolved equation is checked again
and enters the usual acausal analysis pipeline; the independent boundary defines
the derivative, not the inputs required at evaluation time.

For automatic differentiation, the same model can have different derivatives
under different supplied input boundaries. If mass is supplied with velocity,
it is held fixed. If mass is computed from velocity and supplied parameters,
its dependency is included by the chain rule. Previously computed/cached
intermediates never become independent variables. For an inverse calculation
where velocity is not supplied, explicitly declare the mathematical boundary
with `independent=(mass, velocity)` as in the first example.

This initial resolver accepts local scalar acyclic equality systems only.
It excludes every deferred-gradient equation from the source set and rejects
implementations containing transforms or subsystems. It does not resolve
coupled blocks or derivative-defined dependencies. Nested automatic `grad`
calls use the same request boundary; nested explicitly bounded gradients
remain unsupported. All automatic rows in the implementation must resolve
for the request, even if a particular output does not use every such row.
Boundary-free structural inspection is not supported for these implementations.
Missing or overconstrained source dependencies fail explicitly. Expressions
may grow through substitution; plan-level tangent propagation is future work.

## Current limitations

- Supported expression operations are addition, multiplication, negation,
  division and integer literal powers, including negative powers. Constants
  and independent parameters differentiate to zero. Non-integer or variable
  powers, conditional expressions and named-axis reductions or selections
  are unsupported.
- These are local scalar partials. Explicit tensor expressions/selectors
  are rejected. Ordinary pointwise quantity symbols may be broadcast by
  Bilt after tracing; this does not calculate a tensor Jacobian.
- Unit-bearing expressions retain their symbolic factors. Ordinary equation
  dimensional checks apply to the resulting derivative. Zero has Bilt's
  usual context-dependent dimensionality. The original expression must be
  defined and differentiable at the values used; no domain proof is made.
- Outside equation tracing, symbolic `grad` with no explicit boundary treats
  symbols as independent. The `jacobian` and `hessian` helpers still use
  local expression derivatives; use nested automatic `grad` inside an equation
  for model-dependent higher derivatives.
- Bilt uses its existing simplifications; it does not guarantee a canonical
  polynomial form or automatically establish physical correctness.
- These APIs are for symbolic tracing, not direct calls on ordinary
  numerical values, instance sensitivity queries or ODE integration.

Preview errors are raised if the feature is not enabled. Unsupported
symbolic operations raise `BiltSymbolicError`; invalid selectors or
output tuples raise `TypeError` or `ValueError`.
