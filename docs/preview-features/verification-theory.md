# Theory notes for engineers

These notes explain why mathematical verification is useful for
engineering modelling and how Bilt's preview methods work. They assume
familiarity with basic algebra, differentiation and linear algebra, not
formal methods or compiler theory.

You can read the chapters in order or start with a physical question
that matters to your model. Each chapter includes a simple engineering
example, the method behind Bilt's check, how to use it and its limitations.

| Chapter | Why it matters |
| --- | --- |
| [1. Why verify a model?](verification-purpose.md) | Catch errors that survive dimensional checks and successful simulations. |
| [2. Exact symbolic algebra](verification-polynomials.md) | Recognise equivalent equations and detect missing terms without sampling. |
| [3. Conservation by linear algebra](verification-conservation.md) | Check energy, mass and charge accounting, including nonlinear polynomial physics. |
| [4. Physical properties of equations](verification-properties.md) | Check physical responses: derivatives, reference values, signs, bounds, curvature and symmetry. |
| [5. Finding counterexamples](verification-counterexamples.md) | Find an admissible operating condition that demonstrates a violation. |
| [6. Identifying constitutive coefficients](verification-identifiability.md) | Determine which coefficients follow from physical laws and which remain free. |
| [7. Generating candidate laws](verification-synthesis.md) | Generate dimensionally compatible candidate relationships. |
| [8. Choosing checks and understanding limits](verification-limits.md) | Select useful checks and distinguish proofs from numerical evidence. |

For a computer science perspective on the IR, analysis architecture,
proof obligations and implementation trust boundary, see
[Verification implementation](verification-implementation.md).

## Try the methods

The [engineering demonstrators](engineering-verification.md) show
executable scalar examples in mechanics, elasticity, fluid shear,
electrical and thermal systems. The [elastic rod](verified-elastic-rod.md)
combines local verification, symbolic differentiation and spatial
modelling. The [preview overview](index.md) links to the API guides.

## Further reading

These are useful mathematical foundations, not prerequisites for using Bilt.

- Gilbert Strang, *Introduction to Linear Algebra*: rank, nullspaces and
  linear systems.
- David Cox, John Little and Donal O'Shea, *Ideals, Varieties, and
  Algorithms*: polynomial algebra and more general ideal membership.
- Stephen Boyd and Lieven Vandenberghe, *Convex Optimization*: convexity,
  affine constraints and feasible regions.

Read the chapters alongside the [property guide](property-declarations.md),
[conservation guide](conservation-verification.md) and
[constitutive guide](constitutive-identification.md).
