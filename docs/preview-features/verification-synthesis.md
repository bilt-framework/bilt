# 7. Generating candidate laws

## Why generate candidate relationships?

Dimensional analysis is often the first step in developing an
engineering model. If a quantity is a force, energy or power, only
certain combinations of the selected variables can have that dimension.
Writing down all the compatible products manually becomes tedious
when more variables are involved.

Bilt can generate a bounded candidate family automatically, then use
the constitutive identification methods to test which coefficients
are fixed by additional physical laws.

## Example: energy and momentum from mass and velocity

Mass has dimension $M$, velocity has dimension $LT^{-1}$ and energy
has dimension $ML^2T^{-2}$. A product of mass and two velocity factors
has exactly the required energy dimension:

$$
[mv^2]=ML^2T^{-2}.
$$

A candidate law is therefore $E=amv^2$, where $a$ is dimensionless.
The same dimensional reasoning produces $p=bmv$ for momentum.
It cannot tell us that $a=1/2$ or $b=1$; those coefficients require
the physical identities discussed in the previous chapter.

## Example: a thermal link

Suppose the chosen variables are a signed temperature difference
$\Delta T$ and a thermal conductance $G$, measured in W/K.
The product $G\Delta T$ has power dimensions, so a candidate law
is $\dot Q=cG\Delta T$. The slope condition
$\partial\dot Q/\partial(\Delta T)=G$ fixes $c=1$ within this family.
Odd symmetry alone would not determine $c$.

This illustrates how a familiar law can be recovered from the
selected variables and an explicitly supplied constitutive expectation.
It is not a discovery of the underlying material physics from nothing.

## How the candidate search works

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

## Apply this in Bilt

Use `generate_constitutive_basis` to inspect compatible monomials
and `synthesize_constitutive` to generate a family and analyse its
coefficients. See the [constitutive guide](constitutive-identification.md)
and [engineering examples](engineering-verification.md).

A complete empty basis tells you that the selected variables and bounded
form cannot express the target dimension. For instance, a family based
only on velocity cannot generate kinetic energy with a dimensionless
coefficient; mass or another dimensional scale is missing. A larger
degree budget would not necessarily solve that problem.

**Takeaway:** synthesis can reduce the manual search for candidate laws,
but the engineer still chooses variables, dimensions, physical
assumptions and the range of relationships worth considering.

---

Previous: [6. Identifying constitutive coefficients](verification-identifiability.md) · [Theory overview](verification-theory.md) · Next: [8. Choosing checks and understanding limits](verification-limits.md)
