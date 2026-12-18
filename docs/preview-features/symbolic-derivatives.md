# Symbolic differentiation (preview)

Derive equations from physical relationships instead of writing out
derivatives by hand. For example, momentum is the derivative of kinetic
energy with respect to velocity at fixed mass. Bilt constructs symbolic
expressions rather than using numerical finite differences.

Import `grad`, `jacobian` and `hessian` from `bilt`. Enable them with
`preview=True` or `with preview("symbolic_differentiation"):` when defining
the equation. Already defined equations can execute outside the context.

## Example: momentum from kinetic energy

The derivative becomes an ordinary acausal equation, usable to calculate
momentum from velocity or velocity from momentum.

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

## API

| Call | Result |
| --- | --- |
| `grad(expression, wrt=x, preview=True)` | Symbolic derivative; formal state rate in an ODE region with a matching point condition |
| `grad(expression, wrt=(x, y), preview=True)` | Tuple of derivatives in specified order |
| `jacobian((f, g), wrt=(x, y), preview=True)` | Nested tuples, rows by expression and columns by variable |
| `hessian(f, wrt=(x, y), preview=True)` | Nested tuples of second partial derivatives |

Select symbolic equation parameters, not numerical values or arbitrary
expressions. Tuples must be nonempty without repeats. Matrices are tuples,
not named-axis tensors; use individual entries in equations.
Higher derivatives can be constructed by nesting calls.

```python exec="off"
@equation
def curvature(x: float, y: float, result: float) -> bool:
    return result == hessian(x**3 + x * y + y**2, wrt=(x, y), preview=True)[0][0]
```

## Differentiate through model equations

The expression being differentiated may be defined in a separate equation.
Replace the momentum equation in the first example with the following two,
add `energy: Energy` to the interface, and declare
`Energy = Annotated[Quantity, ENERGY]`.

```python exec="off"
@equation
def energy_law(energy: Energy, mass: Mass, velocity: Velocity) -> bool:
    return energy == 0.5 * mass * velocity**2


@equation
def momentum_law(momentum: Momentum, energy: Energy, mass: Mass, velocity: Velocity) -> bool:
    return momentum == grad(energy, wrt=velocity, independent=(mass, velocity), preview=True)
```

The `independent=` tuple specifies independent variables. It must include
every differentiation variable without duplicates. Here mass is held fixed.
This choice does not restrict which inputs may be supplied when solving.

Without `independent=`, a `grad` inside an equation uses the original
supplied inputs. If mass depends on velocity, Bilt includes the dependency
by the chain rule unless mass is supplied. Previously computed or cached
values do not become independent. The differentiation variable must be
supplied; use an explicit tuple for inverse calculations where it is unknown.

Bilt identifies the defining equations, substitutes their expressions and
differentiates the result. It retains the original equations and checks
the derived equation. Explicit derivatives resolve at implementation
construction (or evaluation if automatic derivatives are also present).
Automatic derivatives resolve before numerical planning for each set of inputs.
In a model with the separate [ODE solves preview](ode-solves.md), an
automatic gradient of a state with respect to the coordinate in its
matching `at()` condition is instead retained for integration. Other
gradients retain the algebraic semantics, with the instantaneous states
available as independent quantities.

## Supported cases and limitations

| Aspect | Current scope |
| --- | --- |
| Operations | Addition, multiplication, negation, division, literal integer powers including negative powers |
| Variables | Local scalar derivatives; pointwise quantities can broadcast, but no tensor Jacobians |
| Dependencies | Local scalar acyclic equalities; no transforms, subsystems, coupled blocks or derivative-defined source equations |
| Units | Symbolic unit factors retained; ordinary dimensional checks apply |
| Higher derivatives | Nested automatic gradients share the input boundary; nested explicitly bounded gradients unsupported |

Non-integer or variable powers, conditional expressions, and named-axis
reductions or selections are unsupported. All automatic derivatives must
resolve even if unused by the requested output. Structural inspection without
an input boundary is unavailable for these models; missing or overconstrained
dependencies fail explicitly.

Outside equation tracing, `grad` without `independent=` treats other symbols
as independent. `jacobian` and `hessian` are local expression operations;
use nested automatic `grad` inside equations for model-dependent higher derivatives.

Expressions must be defined and differentiable where used. This preview
does not prove that, guarantee canonical polynomial form, provide numerical
instance sensitivities or integrate ODEs without the separate ODE preview. Zero follows Bilt's context-dependent
dimensionality rules. Substitution can grow expressions.

Missing opt-in raises `BiltPreviewError`; unsupported symbolic operations
raise `BiltSymbolicError`; invalid selectors or tuples raise `TypeError`
or `ValueError`.

See the [elastic rod](verified-elastic-rod.md) for elastic energy differentiation
as a spatial constitutive law.
