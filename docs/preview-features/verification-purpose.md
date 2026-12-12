# 1. Why verify a model?

## Why a successful simulation is not enough

Imagine modelling a spring or an electric heater as part of a larger
system. The solver returns numbers, the units agree and the results
look plausible. Does that tell you that the spring stores the right
amount of energy or that the heater accounts for all its input power?

Not necessarily. A model can be internally solvable but physically
inconsistent. A missing factor, an incorrect sign or an omitted loss
term can go unnoticed, particularly when testing only a nominal operating
point.

Bilt's mathematical verification preview lets you state a physical
expectation separately from the equations used to calculate the result.
It then attempts to establish whether that expectation follows from the
equations, without needing to run a sweep of numerical simulations.

## Example: a missing factor in kinetic energy

Suppose a particle model uses $E=mv^2$ instead of $E=mv^2/2$, while its
momentum is correctly specified as $p=mv$.

For a 2 kg mass travelling at 3 m/s, the model predicts 18 J instead of
9 J. Both answers have the correct units and are nonnegative. Even a
numerical solver that satisfies every equation will return the wrong
energy if the equation itself is wrong.

An independent expectation from Newtonian mechanics is

$$
\frac{\partial E}{\partial v}=p.
$$

The incorrect model gives $2mv$ instead of $mv$. Bilt can detect the
symbolic mismatch without supplying particular mass or velocity values.

This is useful when reviewing unfamiliar components, refactoring a model,
or checking a shared library before it is reused in a larger system.

## What a proof actually says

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

The distinction is between checking equations against physical
expectations and validating those expectations against reality. Both matter.

| Question | Appropriate evidence |
| --- | --- |
| Are the units consistent? | Dimensional checks |
| Does the numerical solution satisfy the equations? | Solver residuals |
| Does a physical relationship follow from the model? | Symbolic verification |
| Does the model describe the real system? | Experiments, reference data and domain expertise |

## Apply this in Bilt

Use [property verification](property-declarations.md) to declare independent
expectations, for example a differential identity or nonnegative energy.
[Physical theories](physical-theories.md) let you reuse expectations across
models with different field names. Check the applicable physical regime
and the independent variables before interpreting results.

A useful workflow is to write the model, identify independently justified
properties, inspect the verification report, then solve and validate the
model numerically. Do not add a property as an equation simply to make
the verification pass.

**Takeaway:** verification complements dimensional analysis and simulation;
it does not replace experimental validation or establish that an entire
model is correct.

---

[Theory overview](verification-theory.md) · Next: [2. Exact symbolic algebra](verification-polynomials.md)
