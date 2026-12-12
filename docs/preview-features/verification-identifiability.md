# 6. Identifying constitutive coefficients

## Why check whether the physical laws determine a model?

An engineer building a new constitutive relationship may know its
functional shape from dimensional reasoning, but not its coefficients.
Or several physical expectations may constrain the coefficients without
uniquely determining them. A numerical solver that selects a particular
value does not necessarily mean the physics justifies that value.

Constitutive identification asks which coefficients are forced by the
specified laws and which are still free. It is especially useful when
developing reusable models or deciding whether a new assumption,
measurement or material parameter is needed.

## Example: recovering kinetic energy and momentum

Instead of supplying a fully specified model, consider a family of possible
relationships,

$$
E=amv^2,\qquad p=bmv .
$$

The energy–momentum identity gives

$$
(2a-b)mv=0.
$$

For this to hold across a state domain with nonempty interior, the
coefficient must vanish: $2a-b=0$. A single operating point, such as
$v=0$, would not justify this conclusion.

Adding the inertia law $\partial p/\partial v=m$ gives $b=1$.
These equalities can be written as a linear system:

$$
\begin{bmatrix}2&-1\\0&1\end{bmatrix}
\begin{bmatrix}a\\b\end{bmatrix}
=\begin{bmatrix}0\\1\end{bmatrix}.
$$

Exact elimination gives $a=1/2,\ b=1$. More generally, the verifier
collects the coefficients of every state monomial to form $Ac=d$.
It solves using a nullspace of the augmented homogeneous system. A
consistent solution has the form

$$
c=c_0+Nz,
$$

where $c_0$ is one solution, columns of $N$ span the free directions
and $z$ contains arbitrary real parameters.

- No free directions: the checked equalities identify the coefficients.
- Free directions remain: the family is underdetermined.
- No solution: the equalities are inconsistent within this family.

This is exact structural identification, not fitting experimental data.
Only constraints affine in the unknown coefficients are supported.
Physical validity still requires the sign conditions, any unchecked laws
and the applicability of the assumed family.

Without the inertia law, any $b=2a$ satisfies the energy–momentum
identity. The model could have the wrong energy and momentum magnitudes
while remaining mutually consistent. This is why testing several
independently justified physical expectations matters.

## Which physical laws add information?

The rank of $A$ counts independent linear constraints. Adding one
property may add several rows. Its rank gain measures the additional
information after the preceding properties. Removing a property and
recomputing rank tests whether it is essential to the consistent equality
solution. Repeatedly removing redundant properties gives one
inclusion-minimal subset, not necessarily the smallest subset.

In the example, energy–momentum removes one degree of freedom, inertia
removes the other, and zero energy at rest adds none: every candidate
already satisfies that boundary value. This is a statement about the
chosen candidate family, not about which laws are fundamental.

In practice this helps an engineer distinguish repeated versions of
the same constraint from a new physical law that removes a genuine
ambiguity. A missing constraint may indicate that experimental
calibration is needed, not that another arbitrary equation should
be added.

## What coefficient values are physically admissible?

Consider a simple resistance model $V=RI$, where $R$ has units of
resistance. Its magnitude may be unknown but passivity requires
$R\geq0$ so that $P=RI^2\geq0$. That requirement restricts the
parameter without identifying a particular resistance.

The same idea applies to a polynomial family with dimensionless
coefficients and declared physical scales. For example, positive
stiffness and nonnegative dissipated power can restrict several
unknown multipliers simultaneously.

Suppose $f(x)=a x^2+b$ must be nonnegative. The termwise method gives
the sufficient constraints $a\geq0,\ b\geq0$. In general each sign
certificate gives affine weak inequalities or equalities in the
coefficients; unknown-sign monomials must have zero coefficient for
this certificate.

Bilt substitutes the equality solution into these constraints and uses
Fourier–Motzkin elimination to remove free variables. For example,
eliminating $z$ from $z\geq a$ and $z\leq b$ gives $a\leq b$.
Repeating this pairing projects the feasible region onto each coefficient
and yields exact bounds, subject to a row budget.

An empty sufficient-certificate region does not prove that no physically
admissible law exists. A unique point in that region is not necessarily
the unique physically admissible point.

## Apply this in Bilt

Use `identify_constitutive` to analyse a supplied model family,
`assess_property_independence` to see which equality properties
contribute information, and `assess_coefficient_region` to combine
the equality solution with sufficient sign conditions. The
[constitutive guide](constitutive-identification.md) demonstrates the
mechanics example using the public API.

These methods do not fit experimental data or search arbitrary
nonlinear parameter spaces. Unchecked laws, incomplete domain
assumptions and nonlinear coefficient constraints limit the result.

**Takeaway:** identification separates what follows from the specified
physics from what still needs a modelling choice or measurement.

---

Previous: [5. Finding counterexamples](verification-counterexamples.md) · [Theory overview](verification-theory.md) · Next: [7. Generating candidate laws](verification-synthesis.md)
