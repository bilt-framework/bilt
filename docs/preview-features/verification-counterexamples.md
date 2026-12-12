# 5. Finding counterexamples

## Why a concrete failing case is useful

A symbolic mismatch tells an engineer that two expressions differ. A
specific operating condition can make the cause easier to understand,
reproduce and discuss with a colleague. It can also distinguish a
genuine violation from a difference that disappears on the admissible
physical domain.

## Example: an incorrect viscous shear law

A Newtonian fluid with dynamic viscosity $\mu$ and shear rate
$\dot\gamma$ has shear stress $\tau=\mu\dot\gamma$. Suppose the
implementation accidentally uses $\tau=-\mu\dot\gamma$ instead.
With the convention $\Phi=\tau\dot\gamma$, the volumetric dissipation
rate becomes

$$
\Phi=-\mu\dot\gamma^2.
$$

A test at zero shear rate returns zero, which appears harmless.
At $\mu=2$ Pa s and $\dot\gamma=3$ per second, the incorrect model
instead gives $\tau=-6$ Pa and $\Phi=-18$ W/m³. This violates
nonnegative dissipation for a passive Newtonian fluid.

These values illustrate an admissible witness, not a claim that
Bilt's bounded search will return exactly these numbers.

## How a candidate becomes a counterexample

An exact symbolic mismatch means two polynomial expressions differ.
It does not necessarily supply a state satisfying the model and physical
domain at which the property fails.

Bilt can search a bounded grid of rational candidate values. It reconstructs
dependent quantities and independently validates the supported model
equations and stated signs before accepting a pointwise violation.
Derivative violations require a certified local coordinate slice;
reflection and exchange violations require two admissible points.

One validated counterexample disproves the property within the represented
domain. An unsuccessful search does not prove it. Additional physical
restrictions not represented in the model remain the caller's responsibility.

The distinction matters in an equation-oriented model: independently
selecting values for every field might produce a negative dissipation
rate while failing to satisfy the model equations. That is not a
counterexample to a property of the model's solutions.

## Apply this in Bilt

Set `counterexamples=True` when using `verify_properties` or
the theory-based `verify`. The report distinguishes `different`
(a formal mismatch), `disproven` (a validated conditional
counterexample), `proven` and `unknown`.

The search uses a finite rational candidate grid and a per-residual
budget. It may miss a violation outside the grid, within a small
interval, or in a model with unsupported equations. Inspect the
witness and validation details before deciding what to change.

The [engineering demonstrators](engineering-verification.md) include
a reversed shear law with a validated counterexample.

**Takeaway:** a counterexample is a reproducible reason to investigate a
model; failure to find one is not evidence that the model is correct.

---

Previous: [4. Physical properties of equations](verification-properties.md) · [Theory overview](verification-theory.md) · Next: [6. Identifying constitutive coefficients](verification-identifiability.md)
