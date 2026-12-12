# Verification implementation: a computer science perspective

Bilt is an embedded, equation-oriented DSL for engineering models. Python
provides the authoring interface; the traced symbolic intermediate
representation (IR), rather than Python's type system, is the subject of
verification. The objective is to establish mathematical consequences of
user-supplied equations and identify missing physical constraints without
requiring a fixed computational direction or a numerical solution.

## Semantic model and design principles

A model denotes a relation over dimensioned quantities. A verification
request supplies a property, an independent coordinate boundary and
assumptions. For a property $P$, the intended judgement is

$$
\forall x\in D:\quad
\bigwedge_i r_i(x)=0 \ \Longrightarrow\ P(x),
$$

where $r_i$ are equation residuals and $D$ is the represented domain.
Physical applicability and external domain restrictions are obligations
of the modeller. This is a description of the intended semantics, not
yet a mechanised formalisation of the entire DSL.

The design separates three concerns:

- **Structural analysis:** select dependency and isolation paths in an
  acausal equation graph.
- **Symbolic semantics:** interpret a restricted expression fragment
  using exact algebra and conservative proof rules.
- **Physical specification:** declare expectations independently of the
  calculation equations, with semantic quantity kinds and explicit
  applicability conditions where reusable theories are used.

Verification is an opt-in, non-mutating analysis. It does not introduce
constraints into the numerical model or choose a solver direction.

## Analysis pipeline

1. **Trace and bind.** Model equations become symbolic expression trees.
   The model IR carries physical dimensions and quantity declarations;
   semantic quantity kinds support matching reusable theory properties.
2. **Resolve dependencies.** For local property checks, a boundary
   resolver uses the equation incidence graph to expand dependent
   quantities. The verifier restricts isolation to nonzero constant
   coefficients rather than assuming that cancellation of a symbolic
   denominator is valid everywhere.
3. **Lower to exact algebra.** Supported expressions are normalised into
   sparse multivariate polynomials over rational coefficients. Monomials
   are canonical sorted tuples of symbol names. Degree and term budgets
   bound expression expansion. Unsupported forms remain unresolved.
4. **Discharge obligations.** Different analyses operate on the resulting
   polynomial representation or, for conservation discovery, directly
   on dimensionally homogeneous polynomial residuals.
5. **Return evidence.** Reports distinguish proofs, symbolic differences,
   validated counterexamples and unknown results, retaining relevant
   assumptions, source equations and mathematical evidence.

## Mathematical and computational foundations

| Analysis | Computer science / mathematical basis |
| --- | --- |
| Expression equivalence | Canonical normal forms in a restricted polynomial ring; exact equality |
| Conservation | Rational linear algebra over residual coefficient vectors; nullspaces and span membership |
| Differential and boundary identities | Symbolic differentiation, substitution and normalisation |
| Sign, bounds and curvature | Conservative termwise sign inference; an abstract-interpretation-style analysis over a small sign domain |
| Exchange symmetry and parity | Equivalence after coordinate transformations |
| Counterexamples | Bounded rational witness search with separate point or local-coordinate validation |
| Constitutive identification | Constraint generation by coefficient matching; exact affine solution spaces |
| Property independence | Rank-based constraint attribution and inclusion-minimal subsets |
| Coefficient admissibility | Sufficient affine sign constraints and bounded Fourier–Motzkin projection |
| Constitutive synthesis | Dimension-directed enumeration of bounded monomial templates followed by constraint-based coefficient identification |

The sign analysis is related to abstract interpretation, but Bilt does
not currently implement a general abstract-interpretation framework or
fixed-point analysis. Likewise, synthesis is a restricted form of
template-based program synthesis, not arbitrary program generation.
The implementation does not rely on SMT or general polynomial ideal
membership.

## Soundness, evidence and trust

The design favours conservative conclusions over completeness. Exact
arithmetic avoids floating-point tolerance in symbolic identities;
unsupported expressions, exhausted budgets and unresolved assumptions
can produce unknown. A symbolic difference alone does not establish a
violation on a feasible physical domain.

Conservation proofs return original residual weights. Gradient-derived
evidence is replayed against supported source isolations and exact
polynomial derivatives. Properties true by construction are distinguished
from independently specified relationships. Counterexample validation
checks supported model equations and assumptions; identification checks
the complete supplied family rather than only selected outputs.

These are evidence-producing algorithms, not a fully proof-producing
compiler with an independently verified checker. The Python
implementation, IR semantics, dimensional interpretation, normaliser,
isolation rules and evidence validators remain part of the trusted
implementation. Exact arithmetic alone does not establish their
soundness. Tests and engineering demonstrators provide regression
evidence, not a formal proof of implementation correctness.

## Implementation map and research direction

The current verification implementation is in Python. Its main layers
are [the public analysis API](https://github.com/bilt-framework/bilt/tree/main/src/bilt/verification),
[model-level analysis and dependency resolution](https://github.com/bilt-framework/bilt/tree/main/src/bilt/core)
and [exact symbolic algebra](https://github.com/bilt-framework/bilt/tree/main/src/bilt/symbolic/_algebra).
The mathematical checks concern Bilt's own IR and runtime model
declarations, independent of the host language.

A natural research direction is to formalise the supported IR fragment
and its denotational semantics, specify each analysis as a sound
judgement, and separate proof search from a small certificate checker.
Algebraic data types, compositional interpretations and mechanised
proofs could provide a useful basis for this work. A functional-language
reference implementation is one possible experiment, not a prerequisite
or an established architectural decision.

See the [engineering theory notes](verification-theory.md) for physical
interpretations and [engineering demonstrators](engineering-verification.md)
for executable examples. The current scope is bounded local scalar
polynomial reasoning, not general nonlinear, tensor or whole-system
verification.
