# Solve ordinary differential equations

!!! warning "Preview"
    Enable the `ode_solves` and `symbolic_differentiation` previews when defining
    differential equations.
    The first implementation supports local first-order initial-value problems
    on the Python backend. Install the optional SciPy dependency with the
    `ode` extra (for example, `bilt[ode]` from the matching Bilt package index).

Bilt can compute state trajectories from declarative equations. A differential
relationship identifies a state and an independent coordinate; an initial
condition locates a value of that state on the coordinate. Neither prescribes
a computational sequence or an integration algorithm.

## A mass–spring oscillator

For a point mass attached to a linear spring, the position and velocity
satisfy

\\[
\frac{dx}{dt} = v, \qquad \frac{dv}{dt} = -\frac{k}{m}x.
\\]

Write both differential relationships and both initial conditions. Request
the usual system fields, supplying a tensor of output times and scalar
parameters.

```python exec="on" source="above"
import numpy as np
from bilt import (
    Implementation,
    Interface,
    Tensor,
    at,
    axis,
    equation,
    field,
    grad,
    preview,
    system,
    tensor,
)


@system
class Oscillator(metaclass=Interface):
    t: Tensor = field()
    x: Tensor = field()
    v: Tensor = field()
    k: float = field()
    m: float = field()
    energy: Tensor = field()
    force: Tensor = field()
    x0: float = field()
    v0: float = field()


with preview("ode_solves", "symbolic_differentiation"):

    @equation
    def motion(x: float, v: float, t: float) -> bool:
        return v == grad(x, wrt=t)

    @equation
    def potential_energy(x: float, k: float, energy: float) -> bool:
        return energy == 0.5 * k * x**2

    @equation
    def restoring_force(force: float, energy: float, x: float) -> bool:
        return force == -grad(energy, wrt=x)

    @equation
    def acceleration(v: float, t: float, force: float, m: float) -> bool:
        return force / m == grad(v, wrt=t)

    @equation
    def position_initial(x: float, t: float, x0: float) -> bool:
        return x0 == at(x, wrt=t, where=0)

    @equation
    def velocity_initial(v: float, t: float, v0: float) -> bool:
        return v0 == at(v, wrt=t, where=0)


sample = axis("time_sample")
implementation = Implementation(
    Oscillator, [motion, potential_energy, restoring_force, acceleration, position_initial, velocity_initial]
)
with implementation:
    model = Oscillator(
        t=tensor(np.linspace(0, 2, 21), over=sample),
        k=4.0,
        m=1.0,
        x0=1.0,
        v0=0.0,
    )
    print(np.round(model.x.values[:3], 4))
    print(np.round(model.v.values[:3], 4))
```

Here numerical values are unitless magnitudes. For dimensioned models, use
the usual `Annotated[Quantity, DIMENSION]` pointwise equation parameters and
`Annotated[QuantityTensor, DIMENSION]` trajectory fields. Bilt checks the
rate's dimension (state divided by coordinate), the initial location's
dimension and the initial value's dimension. The integration operates on
coherent magnitudes and publishes trajectories with the declared coherent
units and the supplied coordinate tensor's named domain.

## API and semantics

- `grad(expression, *, wrt, independent=None, preview=False)` is the same
  [symbolic differentiation operator](symbolic-derivatives.md) used for
  ordinary algebraic models. A gradient of a named state with respect to
  the coordinate of a matching `at()` condition is preserved as a formal
  rate when no explicit `independent=` boundary is given. Other gradients
  are resolved algebraically.
- `at(value, *, wrt, where, preview=False)` declares the state value at an
  initial coordinate. The point condition must be one side of an equality.
  `where` and the other side may be scalar expressions of fixed parameters.
- Opt in with `preview("ode_solves", "symbolic_differentiation")` or
  `preview=True` on each operator when defining equations. Evaluation needs
  no ambient preview context.
- Supply a one-dimensional coordinate tensor. Its values are requested
  output coordinates, not integration steps, and must be strictly increasing
  and finite. Output coordinates may begin after the initial point. This
  preview supports only the single bound output axis.
- Supply scalar parameters, not samples of evolving states. Every state has
  one initial condition at the same coordinate. Backward integration is
  not supported.
- `at()` is available only during `@equation` tracing; the existing
  local symbolic behaviour of `grad()` outside tracing is unchanged.

In the oscillator, `grad(energy, wrt=x)` resolves through the ordinary
potential-energy equation, while `grad(x, wrt=t)` and `grad(v, wrt=t)`
are formal state rates. Both are declarations, not solver instructions.
The instantaneous algebraic independent boundary consists of the supplied
scalar parameters, current states and coordinate. An explicit
`independent=` always requests ordinary algebraic differentiation.

A non-rate automatic gradient of a state-dependent expression with
respect to the coordinate or a fixed parameter is rejected: holding
the state fixed would incorrectly turn a trajectory derivative or
sensitivity into a partial derivative. Use an explicit independent
boundary if a pointwise partial is intended. A coordinate gradient
of an algebraic expression independent of the evolving states is
supported.

## How Bilt plans the calculation

Bilt first identifies evolving states from matching point conditions and
automatic gradients. It replaces formal rate and initial-value nodes with
internal scalar unknowns for the purpose of structural analysis, preserving
the original equations on the implementation. Remaining algebraic gradients
are resolved using the existing symbolic boundary resolver, with ordinary
equations as sources (never rate or initial-condition rows). At the supplied-input boundary it
validates the connected differential region, before making the instantaneous
states available as inputs. This prevents extra state constraints from
silently disappearing from the plan.

Initial values and rates are each computed by a shared ordinary SCC plan.
Algebraic intermediates and supported local coupled linear blocks use the
same lowering machinery as ordinary Bilt models. ODE integration is an optional
backend capability; the selected backend compiles both instantaneous plans
and the outer trajectory operation. The Python backend
integrates all states together using SciPy's adaptive RK45 method
(relative tolerance 1e-8, absolute tolerance 1e-10 in coherent units).
The integration is one operation in the existing backend case, with named
state projections. Requesting another state on the same instance reuses
the already calculated trajectories. Ordinary algebraic outputs can be
planned after integration and reuse those trajectories.

An ordinary algebraic output whose request-scoped constraints do not reach
any evolving state or formal rate is planned directly by the algebraic solver.
It does not require a coordinate tensor, initial values or an ODE-capable
backend. The supplied-input boundary determines this scope; simply being
algebraic does not make an output independent of the differential region.
Independent algebraic blocks also retain the usual opt-in nonlinear solving
behaviour.

## Limitations and next steps

The preview is deliberately restricted to first-order explicit IVPs after
instantaneous algebraic causalisation. It does not implement general DAEs,
higher-order derivative syntax, boundary-value problems, event handling,
sampled forcing, batched states, subsystem composition, partial tensors,
general trajectory differentiation or parameter sensitivities, JAX or
solver configuration. Coupled nonlinear algebraic blocks requiring numerical
initial guesses are not yet supported within the ODE region; enabling
`nonlinear_solving` does not change that restriction. The existing
`solve_options()` controls nonlinear algebraic solves, not ODE integration
tolerances. Reduce higher-order equations to first-order states
explicitly. Equations should have pointwise scalar annotations, without
explicit equation-level required domains.

The numerical tolerances control local integration error estimates. They
do not constitute a proof of a trajectory, a conservation certificate,
or a bound on global error; independent numerical and physical verification
is still necessary. Stiff or badly scaled systems may need different
integration methods or tolerance policies, which are not yet exposed.
