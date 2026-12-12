# 8. Choosing checks and understanding limits

## Choosing an appropriate check

For a new engineering component, start with a physical question rather
than a verification algorithm.

| Engineering question | Check to try |
| --- | --- |
| Does a heater account for all its input power? | [Conservation](verification-conservation.md) |
| Does the spring force agree with the energy law? | [Differential identity](verification-properties.md#differential-identities-do-two-laws-agree) |
| Does a passive fluid model dissipate energy? | [Nonnegative dissipation](verification-properties.md#nonnegative-quantities-and-bounds) |
| Should a response reverse when velocity reverses? | [Reflection parity](verification-properties.md#symmetry-and-parity-should-reversal-or-relabelling-matter) |
| Can a suspected modelling error occur in an admissible state? | [Counterexample search](verification-counterexamples.md) |
| Are additional physical laws or measurements needed? | [Constitutive identification](verification-identifiability.md) |
| What candidate law has the correct dimensions? | [Dimensional synthesis](verification-synthesis.md) |

The right expectations depend on the intended regime, reference frame,
sign convention and accounting boundary.

## Interpret the evidence

A proven property is conditional on the supplied equations and
assumptions. A different symbolic expression does not by itself give
a feasible counterexample. An unknown result can arise from insufficient
information, an unsupported expression or an exhausted computational
budget. Do not treat unknown as either a pass or a failure of physics.

For example, a spring with zero stiffness may satisfy the nonnegative
energy and convexity checks while its equilibrium displacement is
not uniquely determined. A successful check is not a solver
existence or uniqueness guarantee.

## Current mathematical and computational limits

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

## A practical modelling workflow

1. Declare physical quantities and equations; check dimensions.
2. Select independent physical expectations and state assumptions.
3. Inspect proofs, mismatches, unknown results and counterexamples.
4. Investigate unsupported cases using independent mathematical or
   numerical checks rather than modifying a model merely to obtain a proof.
5. Solve representative forward and inverse problems, compare against
   analytical solutions or measurements, and test domain boundaries.

The [elastic rod worked example](verified-elastic-rod.md) illustrates
this combination of local scalar checks and numerical validation of
a spatial model.

**Takeaway:** Bilt's verification preview is a tool for assessing
particular mathematical claims about engineering models, not a general
certification system.

---

Previous: [7. Generating candidate laws](verification-synthesis.md) · [Theory overview](verification-theory.md)
