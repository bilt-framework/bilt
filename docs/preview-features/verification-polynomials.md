# 2. Exact symbolic algebra

## Why compare equations rather than numbers?

Two engineers may write the same spring law in different forms. One uses
the change in length; another expands the product of stiffness and the
two endpoint displacements. Testing the equations at a single
displacement cannot establish whether they agree everywhere.

In Bilt, equations can be rearranged and combined without choosing a
fixed calculation direction. A common symbolic representation helps
the verifier recognise when apparently different expressions are equal.

## Example: energy stored in a spring

Let $x$ be displacement, $k$ stiffness and $x_0$ the unstretched
position. The stored energy can be written in either form:

$$
U_1=\frac12 k(x-x_0)^2,
$$

$$
U_2=\frac12 kx^2-kxx_0+\frac12 kx_0^2.
$$

Expanding the first expression and subtracting the second gives zero.
Bilt does not need to select values for $k$, $x$ or $x_0$.

It can also detect a missing cross term. If the second expression instead
omits $-kxx_0$, the difference is $-kxx_0$, not zero. A numerical test
with $x_0=0$ would miss that error.

## How Bilt represents an expression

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

For the spring example, collecting factors produces the following
coefficient vectors. A monomial is simply a product of variables;
repeated variables correspond to powers.

| Expression | $kx^2$ | $kxx_0$ | $kx_0^2$ |
| --- | ---: | ---: | ---: |
| Expanded $U_1$ | $1/2$ | $-1$ | $1/2$ |
| $U_2$ | $1/2$ | $-1$ | $1/2$ |
| Difference | $0$ | $0$ | $0$ |

This representation is particularly useful when model equations are
combined, differentiated or substituted into one another. It is not a
numerical approximation or a linearisation.

## Apply this in Bilt

The normaliser is used internally by [property verification](property-declarations.md),
[conservation verification](conservation-verification.md) and
[constitutive identification](constitutive-identification.md). You write
ordinary model equations; you do not need to assemble the polynomial
coefficient vectors yourself.

The supported polynomial fragment is narrower than Bilt's general
symbolic expression language. For example, an exponential material law
or a variable denominator may be meaningful in a model without being
supported by these verification algorithms. Algebraic expansion also
has size limits.

**Takeaway:** exact comparison can catch errors missed at particular
operating points, but it is not general symbolic simplification.

---

Previous: [1. Why verify a model?](verification-purpose.md) · [Theory overview](verification-theory.md) · Next: [3. Conservation by linear algebra](verification-conservation.md)
