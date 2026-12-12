# Theory notes: mathematical verification for engineers

Bilt's verification preview uses symbolic algebra to check relationships
between physical quantities. These notes explain the mathematics behind the
checks, using familiar engineering examples rather than programming-language
theory. Basic algebra, differentiation and linear algebra are sufficient.

## 1. What is being verified?

A model defines equations $r_i(x)=0$, where each residual $r_i$ is the
left side minus the right side of an equation. A property is a separate
claim about solutions, for example conservation of energy, a positive
dissipation rate or a relationship between energy and momentum.

A proof of $q(x)=0$ establishes an implication:

$$
r_1(x)=\cdots=r_n(x)=0,\quad x\in D
\quad\Longrightarrow\quad q(x)=0 .
$$

Here $D$ represents the applicable state domain. The caller supplies the
independent variables and relevant sign assumptions and establishes physical
applicability. The proof does not establish that a solution exists, that it
is unique, or that the equations describe nature correctly.

For instance, kinetic energy $E=mv^2$ has the correct dimension and is
nonnegative for $m\geq0$, but its velocity derivative is $2mv$, not
the independently expected momentum $p=mv$. Dimensional checks and
mathematical properties catch different classes of errors.

## 2. Exact polynomial algebra

Many engineering laws are polynomials in the chosen quantities: Ohm's law,
quadratic energy, and products of flow rate and specific enthalpy.

A polynomial is stored as a sum of terms, each consisting of a rational
coefficient and a product of variables (a *monomial*). For example,

$$
(mv^2+mv^2)-2mv^2=0.
$$

Expanding products, sorting factors and collecting equal monomials gives a
common representation. Two supported expressions are identical if their
difference has no nonzero coefficients.

Coefficients use exact rational arithmetic. Decimal floating-point literals
are interpreted using their stored decimal spelling; this does not recover
an exact real number intended by the modeller or make the numerical solver
exact. Dimensional compatibility is checked separately.

The normaliser supports addition, multiplication, integer nonnegative
powers, negation and division by nonzero scalar constants. Variable
denominators, general transcendental functions and arbitrary piecewise
expressions are not in this proof fragment.

## 3. Conservation by linear algebra

Suppose a model contains electrical input $VI$, useful heat $H$ and
heat loss $L$, with efficiency $\eta$:

$$
r_1=H-\eta VI,\qquad
r_2=L-(1-\eta)VI.
$$

Adding these residuals cancels the efficiency terms:

$$
-r_1-r_2=VI-H-L.
$$

If both model equations hold, the expected power balance follows. The
weights $(-1,-1)$ form a proof certificate that can be checked by
reconstructing the polynomial on the right.

Bilt represents residuals as rows of a matrix, with columns for distinct
monomials. To discover boundary identities, it finds linear combinations
that eliminate all columns containing excluded variables. This is a
nullspace calculation using exact rational arithmetic.

To verify a specified balance, Bilt checks whether its coefficient vector
lies in the span of the discovered identities and returns the corresponding
original equation weights. It groups equations by physical dimension so
these combinations are dimensionally homogeneous.

### The physics need not be linear

The linear algebra acts on **equation coefficients, not physical state
variables**. A column may represent a nonlinear product such as $VI$,
$I^2$ or $KI^3$. Bilt does not linearise the physical equations around
an operating point.

For example, consider a steady nonlinear resistor on a nonnegative-current
operating domain, with voltage $V$, current $I$ and constitutive law

$$
V=RI+KI^2.
$$

Here $R$ and $K$ are declared quantities with dimensions of voltage/current
and voltage/current squared, respectively. Suppose the supplied power $P$
and dissipated heat rate $H$ are modelled by

$$
\begin{aligned}
r_P &= P-RI^2-KI^3,\\
r_H &= H-RI^2-KI^3.
\end{aligned}
$$

Both residuals have power dimensions and degree at most four (counting
$R$ and $K$ as polynomial factors). The coefficient matrix, using columns $(P,H,RI^2,KI^3)$, is simply

$$
M=\begin{bmatrix}
1&0&-1&-1\\
0&1&-1&-1
\end{bmatrix}.
$$

The row combination $(1,-1)M=(1,-1,0,0)$ proves $P-H=0$ exactly,
despite the nonlinear current dependence. No numerical solution, Taylor
expansion or assumption of linear resistor behaviour is needed. This
certificate checks the supplied power balance, not whether the resistor
law is empirically correct or whether the resistor is passive.

### Where the method stops

Consider instead a model that expresses input power through voltage and
current, keeping the voltage law as a separate equation:

$$
\begin{aligned}
r_1 &= V-RI-KI^2,\\
r_2 &= P-VI,\\
r_3 &= H-RI^2-KI^3.
\end{aligned}
$$

The balance still follows mathematically, since

$$
r_2-r_3+Ir_1=P-H.
$$

But the multiplier $I$ depends on the physical state. The current
conservation algorithm cannot construct this certificate from these
residuals alone. This is a limitation of the proof method, not a
failure of energy conservation.

- **Constant multipliers only.** Bilt finds rational linear combinations
  of existing residuals, not combinations with variable-dependent
  multipliers. The voltage-law example above requires multiplication by
  current; it is outside this method unless suitable power residuals are
  already present. General polynomial ideal membership is not performed.
- **Restricted polynomial expressions.** Variable denominators,
  exponentials, arbitrary piecewise laws and other unsupported functions
  cannot be treated as arbitrary new monomial columns.
- **Dimensional homogeneity.** Combined residuals must have a common
  physical dimension, and every monomial must have that dimension.
  Dimensionful numerical coefficients are not supported by this
  discovery method; declared dimensional quantities can represent them.
- **Bounded size and scope.** The current conservation analysis handles
  local scalar-compatible polynomial equalities of degree at most four,
  up to 256 terms per polynomial and 32 equations per dimension group.
  Explicit tensor and subsystem conservation proofs are not supported.
- **Conditional evidence.** A certificate proves an implication from
  the supplied equations, not feasibility, uniqueness or the validity
  of the physical assumptions. Duplicating a law in two equations can
  make a balance true by construction.

A failure to find a certificate means the method has not established
the law, not that conservation fails. Nor does support for nonlinear
polynomial verification imply support for general nonlinear coupled
numerical solving.

A separate operating-point diagnostic evaluates a balance at supplied or
computed values. A numerical residual is useful for debugging but is not
a proof, and the supplied observations need not satisfy every model equation.

## 4. Properties of a relationship

For local scalar models, Bilt can express dependent variables in terms of a
specified independent boundary. It substitutes defining equations using
supported constant-coefficient isolation steps. An isolated variable must
have a nonzero constant coefficient; a general nonlinear implicit solve is
not used as a proof.

### Differential identities and boundary values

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

### Signs, monotonicity and convexity

For scalar Newtonian shear, $\tau=\mu\dot\gamma$, volumetric dissipation is

$$
\Phi=\tau\dot\gamma=\mu\dot\gamma^2\geq0
\quad\text{if }\mu\geq0.
$$

Even powers are nonnegative, and a sign assumption on an odd-power factor
can establish the sign of a product. If all terms have the required weak
sign, their sum does too.

The same method checks a lower bound by proving $f-L\geq0$, an upper
bound by proving $U-f\geq0$, monotonicity by checking the first derivative,
and scalar convexity by checking the second derivative.

This rule is sufficient but incomplete. For example,
$x^2-2x+1=(x-1)^2$ is nonnegative on the real line, but the expanded
terms have mixed signs. Bilt does not generally factor expressions or
perform arbitrary inequality solving. Derivative signs imply the usual
monotonicity or convexity conclusions on appropriate intervals; the caller
establishes the applicable domain.

### Exchange symmetry and reflection

Exchange symmetry checks $f(x,y)-f(y,x)=0$.
An even function satisfies $f(-x)-f(x)=0$; an odd function satisfies
$f(-x)+f(x)=0$. Thus kinetic energy is even in velocity and momentum is
odd. Substitution and exact coefficient comparison check these identities.

The exchange must preserve dimensions and the physical domain. Reflection
requires an admissible reflected state; a one-sided sign assumption on the
reflected coordinate is not sufficient.

## 5. Counterexamples: disproving a property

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

## 6. Constitutive identifiability: what determines a coefficient?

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

### Which physical laws add information?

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

### Sign constraints on coefficients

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

## 7. Generating a candidate family from dimensions

For a target dimension $[Y]$, Bilt enumerates products of selected
coordinates $x_i$ satisfying

$$
\prod_i [x_i]^{n_i}=[Y],
\qquad n_i\in\mathbb{Z}_{\geq0},\quad \sum_i n_i\leq3.
$$

For mass and velocity, the only such energy monomial is $mv^2$.
Bilt assigns a dimensionless unknown coefficient to each compatible
monomial, then applies the same equality identification and sign analysis.

This is a bounded form of physics-constrained symbolic synthesis.
Dimensions restrict candidate structure but do not determine numerical
multipliers or physical applicability. Negative powers, arbitrary
functions, dimensional coefficients and unselected variables are not
generated. A complete empty basis is different from an exhausted search.

## 8. What is supported today?

| Method | Main limit |
| --- | --- |
| Polynomial normalisation | Degree 4 and 256 terms by default |
| Conservation combinations | 32 equations per dimension group; constant rational weights |
| Local property verification | Scalar-compatible local equalities; restricted isolation and derivative coverage |
| Counterexample search | 256 candidate points per residual by default |
| Coefficient identification | 32 coefficients and 256 equality rows |
| Coefficient-region projection | 512 inequality rows by default, including intermediate work |
| Basis generation | Degree 3; 4096 candidate monomials per target by default |

These limits keep analysis bounded. Unsupported cases and exhausted
budgets may return unknown rather than a mathematical conclusion.
The preview does not provide general nonlinear theorem proving, explicit
tensor proofs, general domain feasibility, or a machine-checked proof of
Bilt's own implementation.

## Further reading

These are useful mathematical foundations, not prerequisites for using Bilt.

- Gilbert Strang, *Introduction to Linear Algebra*: rank, nullspaces and
  linear systems.
- David Cox, John Little and Donal O'Shea, *Ideals, Varieties, and
  Algorithms*: polynomial algebra and more general ideal membership.
- Stephen Boyd and Lieven Vandenberghe, *Convex Optimization*: convexity,
  affine constraints and feasible regions.

Start with the [property guide](property-declarations.md), then try the
[engineering examples](engineering-verification.md). The
[conservation guide](conservation-verification.md) and
[constitutive identification guide](constitutive-identification.md) explain
the corresponding APIs.
