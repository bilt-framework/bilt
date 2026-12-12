# 3. Conservation by linear algebra

## Why check conservation before solving?

A steady heater must account for the energy entering and leaving its
boundary. If a model omits part of the heat loss, an optimizer may still
find a numerical solution and exploit the error to predict unrealistically
high performance. Mass, charge and energy balances are useful independent
checks on the equations used to construct components.

The important engineering question is not just whether the balance
happens to hold at a nominal operating point, but whether it follows
from the model whenever the model equations hold.

## Example: a heater with losses

Suppose a model contains electrical input $VI$, useful heat $H$ and
heat loss $L$, with efficiency $\eta$:

$$
r_1=H-\eta VI,\qquad
r_2=L-(1-\eta)VI.
$$

Negating and adding the two residuals cancels the efficiency terms:

$$
-r_1-r_2=VI-H-L.
$$

If both model equations hold, the expected power balance follows. The
weights $(-1,-1)$ form a proof certificate that can be checked by
reconstructing the polynomial on the right.

For example, at 1 kW electrical input and 80% efficiency, the useful
heat is 800 W and the loss is 200 W. A mistaken factor of one half in
the loss equation gives only 100 W of loss, leaving 100 W unaccounted
for. The [heater worked example](conservation-verification.md)
demonstrates both the symbolic check and the numerical diagnostic.

## How the linear algebra works

Bilt represents residuals as rows of a matrix, with columns for distinct
monomials. To discover boundary identities, it finds linear combinations
that eliminate all columns containing excluded variables. This is a
nullspace calculation using exact rational arithmetic. A nullspace here
means the combinations of rows that cancel the unwanted columns.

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

## Apply this in Bilt

Use `discover_conservation` to find candidate identities and
`verify_conservation` to test the particular balance you expect.
Specify a physical boundary and dimension, then interpret the returned
equation weights. For a numerical diagnostic, use
`assess_expected_conservation`. The
[conservation API guide](conservation-verification.md) includes the
executable heater example.

For example, when reviewing a component with several inlet and outlet
flows, choose signs and accounting boundaries independently of its
implementation. Do not mistake a discovered algebraic identity for an
automatically identified physical conservation law.

**Takeaway:** nonlinear polynomial physics can be checked exactly using
linear algebra on the coefficients, provided the desired law is a
constant-weight combination of supported residuals.

---

Previous: [2. Exact symbolic algebra](verification-polynomials.md) · [Theory overview](verification-theory.md) · Next: [4. Physical properties of equations](verification-properties.md)
