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

### Multiple interpretations of one language

Consider the relation $P=Fv$. Its expression tree has several useful
interpretations. Numerical evaluation maps symbols to values and multiplication
to a numerical operation. Dimensional analysis instead maps quantities to
dimension vectors, with multiplication represented by vector addition.
Polynomial normalisation maps the same multiplication to monomial convolution.
Dependency analysis records which symbols occur, while differentiation
constructs another symbolic expression.

| Interpretation | Result for $Fv$ |
| --- | --- |
| Numerical | $20$ W for $F=10$ N and $v=2$ m/s |
| Dimensional | $[M L^2 T^{-3}]$ |
| Dependency | $\{F,v\}$ |
| Differentiation at fixed force | $\partial(Fv)/\partial v=F$ |
| Polynomial | A single monomial with coefficient $1$ |

This illustrates a possible compositional semantics: give each expression
constructor an interpretation in an appropriate mathematical domain. It is
not a claim that every current Bilt analysis is implemented as a fold.
Equation isolation and whole-model planning additionally require global
incidence information.

Acausal composition poses a related semantic question. If two components
denote relations, their composition can be described by conjunction followed
by existential projection of internal variables. A future verification system
could derive interface-level contracts under that interpretation, without
expanding every subsystem equation on every request. Current local
verification does not establish such general compositional contracts.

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

## Worked example: an exact conservation certificate

Consider a nonlinear resistive link whose constitutive equations supply
the electrical power $P$ and heat dissipation $H$:

$$
P=RI^2+KI^3,\qquad H=RI^2+KI^3.
$$

The residuals are $r_1=P-RI^2-KI^3$ and
$r_2=H-RI^2-KI^3$. Using the ordered monomial basis
$z=(P,H,RI^2,KI^3)^{\mathsf T}$, their coefficients form the matrix

$$
A=
\begin{pmatrix}
1&0&-1&-1\\
0&1&-1&-1
\end{pmatrix},
\qquad Az=0.
$$

The monomial entries of $z$ are not assumed to be independent physical
variables. They are a coordinate basis for polynomial expressions.
The target $g=P-H$ has coefficient vector
$c=(1,-1,0,0)^{\mathsf T}$. Finding a constant residual certificate
amounts to solving

$$
A^{\mathsf T}\lambda=c.
$$

Here $\lambda=(1,-1)^{\mathsf T}$ gives $g=r_1-r_2$. The certificate
is checkable by multiplying exact rational coefficient vectors, or by
normalising $g-\sum_i\lambda_i r_i$ and checking for zero. It establishes
the equality on any model solution; it does not establish the existence
of such solutions or nonnegative dissipation.

This example is nonlinear in the physical variables but linear in the
unknown certificate weights. The conservation algorithms exploit this
distinction. See [conservation theory](verification-conservation.md) for
the engineering interpretation and the current dimensional and polynomial
restrictions.

### Research extension: dimension-directed polynomial certificates

Now express the same link using an intermediate voltage:

$$
r_1=V-RI-KI^2,\quad
r_2=P-VI,\quad
r_3=H-RI^2-KI^3.
$$

The conservation certificate is $g=Ir_1+r_2-r_3$. The factor $I$ is
state-dependent, so the current constant-weight method cannot construct
this certificate from these residuals alone.

A proposed extension would search for bounded polynomial multipliers
$p_i$ in $g=\sum_i p_i r_i$. This is a restricted polynomial ideal
membership problem. Enumerating admissible monomial multiples of
residuals reduces a bounded search to another exact linear system.

Physical dimensions can constrain the enumeration: a homogeneous
multiplier must have dimensions $[p_i]=[g]/[r_i]$. In the example,
$[g]/[r_1]$ is current, so $I$ is compatible whereas $V$ is not.
Bilt already uses dimension-directed enumeration for constitutive
synthesis, but does not yet apply it to this certificate search.

This is a testable research hypothesis, not a demonstrated speedup.
A comparison should hold the degree and resource budgets fixed, vary
equation formulation, and measure candidate counts, matrix sparsity,
runtime and certificate coverage against an unfiltered bounded search.
General polynomial ideal membership is not complete for all consequences
over the reals with inequalities; domain-aware reasoning remains distinct.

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

### Towards a small certificate checker

A useful target architecture separates an untrusted search algorithm
from a small checking kernel. A certificate would identify source
equations, the supported expression interpretation, assumptions and the
steps that connect them to a conclusion.

For constant-weight conservation, checking could consist of validating
the residual provenance and dimensions, normalising each polynomial,
and checking the exact coefficient identity. Derivative certificates
would additionally need a justified independent-variable boundary
and valid substitution steps. Counterexamples require admissibility
and property violation checks, rather than an algebraic identity.

A formal soundness theorem would relate checker acceptance to the
relational semantics above. Establishing it requires specifying
partial operations and domain restrictions, not merely choosing a
functional implementation language.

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

## Related research

These connections provide starting points for collaboration, not a
claim that Bilt introduces the underlying mathematical methods.

| Research area | Connection and distinction |
| --- | --- |
| Units-of-measure type systems | Kennedy's dimensional polymorphism and invariance results suggest a formal account of dimension-directed reasoning. Bilt currently checks dimensions in traced models, not through a polymorphic host-language type system. |
| Scientific program analysis | CamFort analyses scientific Fortran programs, including units of measure. Bilt instead has access to an explicit relational model IR and can ask about consequences of the equations. |
| Abstract interpretation | Conservative sign reasoning suggests abstract domains and sound transfer functions. General fixed-point analysis is not currently implemented. |
| Type-directed synthesis | Hughes and Orchard use graded resource constraints to prune candidate programs. Bilt's dimension-compatible monomial search is a distinct restricted synthesis problem with a related search-pruning principle. |
| Proof-producing analysis | Separating certificate search and validation offers a route towards stronger assurance than testing alone. |
| Relational semantics and composition | Acausal component interfaces motivate reasoning about existential projection, shared quantities and compositional contracts. |

## Research questions and evaluation

| Question | Proposed evaluation |
| --- | --- |
| Do dimensions improve certificate search? | Compare dimension-filtered and unfiltered polynomial multiplier searches on equivalent engineering formulations. |
| Can local reasoning compose across component boundaries? | Specify interface contracts and test their preservation under relational composition, starting with small networks. |
| Can common IR interpretations be specified systematically? | Formalise a scalar fragment and compare executable reference interpretations for dimensions, polynomials and differentiation. |
| Can a small checker validate independently generated evidence? | Specify certificate formats, prove checking rules sound for the fragment and test deliberately corrupted certificates. |
| How much physical specification is needed to identify a law? | Measure rank, remaining coefficient freedom and the effects of removing independent constraints from engineering examples. |

These questions are deliberately scoped to distinguish mathematical
soundness, proof-search coverage and performance. For example, a
faster search that finds fewer certificates is not necessarily an
improvement; a validated counterexample provides different evidence
from a failed proof search. A reference implementation in Haskell
could help explore algebraic representations and executable semantics,
while the Python implementation provides an existing engineering
testbed. Neither language choice itself establishes a sound verifier.

### Selected references

- Andrew Kennedy (1996), [Programming languages and dimensions](https://www.cl.cam.ac.uk/techreports/UCAM-CL-TR-391.html).
- Patrick Cousot and Radhia Cousot (1977), [Abstract interpretation: a unified lattice model for static analysis of programs by construction or approximation of fixpoints](https://doi.org/10.1145/512950.512973).
- Matthew Danish et al. (2018), [Learning Units-of-Measure from Scientific Code](https://kar.kent.ac.uk/79924/).
- Jack Hughes and Dominic Orchard (2021), [Resourceful Program Synthesis from Graded Linear Types](https://doi.org/10.1007/978-3-030-68446-4_8).

See the [engineering theory notes](verification-theory.md) for physical
interpretations and [engineering demonstrators](engineering-verification.md)
for executable examples. The current scope is bounded local scalar
polynomial reasoning, not general nonlinear, tensor or whole-system
verification.
