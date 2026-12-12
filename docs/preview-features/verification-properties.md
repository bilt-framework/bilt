# 4. Physical properties of equations

## Why check properties besides conservation?

An energy balance might hold even when a component behaves in an
unphysical way. For example, a spring could have negative stored energy,
a heat exchanger could transport heat in the wrong direction, or a
resistor could produce rather than dissipate power. Which expectations
are appropriate depends on the physical regime and sign convention.

Property checks let you express these expectations independently of
the calculation equations.

## How Bilt examines a relationship

For local scalar models, Bilt can express dependent variables in terms of a
specified independent boundary. It substitutes defining equations using
supported constant-coefficient isolation steps. An isolated variable must
have a nonzero constant coefficient; a general nonlinear implicit solve is
not used as a proof.

For example, a model might define extension from two positions, then
define force from extension. Substitution lets Bilt examine the resulting
force law in terms of chosen independent coordinates rather than treating
each dependent quantity as unrelated.

## Differential identities: do two laws agree?

A linear spring with extension $x$ and positive stiffness $k$ stores

$$
U=\frac12 kx^2.
$$

For the convention in which $F$ is the tensile force required to extend
the spring, $F=\partial U/\partial x=kx$. If a separately specified force
law is $F=-kx$, this identity reveals a sign error in that convention.
A restoring force on an attached mass uses the opposite sign; it would
be wrong to apply the same expectation without accounting for that
difference.

Use \`DifferentialIdentity\` to check a relationship between an energy
derivative and another model quantity.

If $E=\tfrac12mv^2$, differentiating at fixed mass gives

$$
\frac{\partial E}{\partial v}=mv.
$$

Bilt compares this expression with the expanded expected quantity.
A boundary condition such as $E(m,0)=0$ is checked by substituting
the specified value and comparing the remaining polynomial exactly.

When a model defines momentum using the same gradient that is checked,
the identity may be true by construction. Bilt records the origin of the
evidence so this is not mistaken for an independent physical test.

## Boundary values: is the reference state right?

A stress-free spring at zero extension should have zero tensile force.
A stored-energy convention might also set its energy to zero there.
These checks can expose an unintended offset, which may affect an
energy budget or an initial condition.

Use \`BoundaryValue\` to substitute a specified coordinate value while
holding other declared coordinates fixed. A boundary expectation must
come from the physical model; a preloaded spring, for example, need not
have zero force at the chosen reference position.

## Nonnegative quantities and bounds

A passive resistor should dissipate, rather than generate, electrical
power. Likewise, the dissipation rate of a Newtonian fluid should not
be negative. This matters because an optimizer may exploit an
unphysical energy source if it is present in a component model.

For scalar Newtonian shear, $\tau=\mu\dot\gamma$, volumetric dissipation is

$$
\Phi=\tau\dot\gamma=\mu\dot\gamma^2\geq0
\quad\text{if }\mu\geq0.
$$

Even powers are nonnegative, and a sign assumption on an odd-power factor
can establish the sign of a product. If all terms have the required weak
sign, their sum does too.

Use \`NonNegative\` for dissipation and stored energy where appropriate.
Use \`Bounds\` for requirements such as an efficiency between zero and
one, provided the efficiency definition and system boundary justify
those limits. Checking a bound does not establish that the model
computes the correct efficiency.

## Monotonicity: does the response move in the right direction?

For a positive-stiffness spring, increasing extension should not
decrease tensile force:

$$
\frac{\partial F}{\partial x}=k\geq0.
$$

This can detect a reversed constitutive response even if every
equation is dimensionally valid. A thermal conductance model similarly
expects heat flow to increase with the signed temperature difference
for fixed nonnegative conductance.

Use \`Monotonicity\` to check the sign of a first derivative with
respect to a selected coordinate.

## Convexity: does the restoring response stiffen or remain stable?

For the same elastic spring, stored energy has curvature

$$
\frac{\partial^2 U}{\partial x^2}=k\geq0.
$$

This establishes convexity in extension and means the energy has
nonnegative curvature. It is useful when reasoning about the stability
of a scalar elastic constitutive law. It does not establish stability
of the entire connected structure, nor strict convexity or uniqueness
when stiffness is zero.

Use \`Convexity\` to check a second derivative in a single variable.
The current verifier does not establish joint convexity in several
coordinates.

This rule is sufficient but incomplete. For example,
$x^2-2x+1=(x-1)^2$ is nonnegative on the real line, but the expanded
terms have mixed signs. Bilt does not generally factor expressions or
perform arbitrary inequality solving. Derivative signs imply the usual
monotonicity or convexity conclusions on appropriate intervals; the caller
establishes the applicable domain.

## Symmetry and parity: should reversal or relabelling matter?

For an unbiased linear spring, reversing extension reverses tensile
force, but leaves stored energy unchanged. An unexpected even term in
force or odd term in energy may indicate a sign mistake or a missing
physical asymmetry. A spring that behaves differently in tension and
compression would not necessarily satisfy this expectation.

In a model of two identical parallel branches, exchanging compatible
branch quantities should leave their total unchanged. This is a useful
test of equations that are intended to treat the branches equally.

Exchange symmetry checks $f(x,y)-f(y,x)=0$.
An even function satisfies $f(-x)-f(x)=0$; an odd function satisfies
$f(-x)+f(x)=0$. Thus kinetic energy is even in velocity and momentum is
odd. Substitution and exact coefficient comparison check these identities.

The exchange must preserve dimensions and the physical domain. Reflection
requires an admissible reflected state; a one-sided sign assumption on the
reflected coordinate is not sufficient.

Use `Symmetry`, `Even` and `Odd` for these respective expectations.

## Apply this in Bilt

The [property guide](property-declarations.md) lists the declarations
and explains the independent boundary and sign assumptions. The
[elastic rod example](verified-elastic-rod.md) checks the local
constitutive law and then solves the spatial model. Its scalar checks
are not proofs of the tensor connectivity.

**Takeaway:** choose properties because of a physical argument, not
because the declaration exists. They catch different modelling errors
and none alone guarantees that a component is correct.

---

Previous: [3. Conservation by linear algebra](verification-conservation.md) · [Theory overview](verification-theory.md) · Next: [5. Finding counterexamples](verification-counterexamples.md)
