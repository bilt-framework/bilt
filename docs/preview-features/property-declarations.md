# Verifying mathematical properties (preview)

Dimensional consistency cannot detect every modelling error. An incorrect
kinetic energy coefficient, for example, can preserve units and non-negativity
but violate the relationship between energy and momentum.

Use `verify_properties` to check expectations against model equations before
solving. The expectations do not add equations or change the model.

## Example: kinetic energy and momentum

The following model deliberately omits the factor of one half in kinetic
energy. Declare the properties by field name and specify the independent
variables and assumptions.

```python exec="on" source="above"
from typing import Annotated

from bilt import Implementation, Interface, Quantity, equation, field, system
from bilt.units.dimensions import ENERGY, LENGTH, MASS, TIME
from bilt.verification import verify_properties
from bilt.verification.properties import Convexity, DifferentialIdentity, NonNegative

Mass = Annotated[Quantity, MASS]
Velocity = Annotated[Quantity, LENGTH / TIME]
Energy = Annotated[Quantity, ENERGY]
Momentum = Annotated[Quantity, MASS * LENGTH / TIME]


@system
class Particle(metaclass=Interface):
    m: Mass = field()
    v: Velocity = field()
    e: Energy = field()
    p: Momentum = field()


@equation
def energy(e: Energy, m: Mass, v: Velocity) -> bool:
    return e == m * v**2


@equation
def momentum(p: Momentum, m: Mass, v: Velocity) -> bool:
    return p == m * v


report = verify_properties(
    Implementation(Particle, [energy, momentum]),
    (
        DifferentialIdentity("e", "v", "p", ("m",)),
        NonNegative("e"),
        Convexity("e", ("v",), ("m",)),
    ),
    independent=frozenset({"m", "v"}),
    assumptions={"m": "nonnegative"},
    preview=True,
)
assert tuple(result.status for result in report.results) == ("different", "proven", "proven")
assert not report.all_proven
```

The energy–momentum differential identity is different, although
non-negativity and convexity are proven under the assumption of nonnegative
mass. The report records evidence, assumptions, independent variables and
source equations where available.

## Available properties

| Declaration | Meaning |
| --- | --- |
| `DifferentialIdentity` | Partial derivative equals another quantity |
| `NonNegative` | Quantity is at least zero |
| `Bounds` | Inclusive lower or upper bound |
| `Monotonicity` | Nondecreasing or nonincreasing in one variable |
| `Convexity` | Convex in one variable (joint convexity is not implemented) |
| `BoundaryValue` | Exact value at specified variable values |
| `Symmetry` | Unchanged when two compatible variables are exchanged |
| `Conservation` | Signed sum of quantities is zero |

Import declarations from `bilt.verification.properties`. Constructing them
needs no opt-in. Numerical boundary values, weights and bounds use exact
integers or Fractions in coherent units.

## Verify a model

Call `verify_properties(implementation, properties, independent=..., assumptions=..., preview=True)`
or enable the `mathematical_verification` context. Independent fields specify
which variables are varied or held fixed, not necessarily the inputs to a
later solve. For derivative properties, include the differentiation variables
and the declared held-constant variables. Sign assumptions may be
`nonnegative` or `nonpositive` on independent fields only.
Do not assume the property you want to prove.

| Status | Meaning |
| --- | --- |
| `proven` | The property follows from the equations under the stated assumptions |
| `different` | An exact symbolic mismatch was found |
| `unknown` | The verifier could not establish the property |

`report.all_proven` is true only for a nonempty report with every property
proven. A mismatch is not a validated counterexample on a feasible physical
domain; an unknown result does not establish a violation. Verification is
explicit and does not automatically block solving.

## Supported cases and limitations

Bilt expands dependent quantities into scalar polynomial expressions of
the independent variables and checks identities, signs or derivatives.
Equations must be local scalar-compatible equalities with constant-coefficient
isolation (the unknown being isolated has a constant nonzero coefficient).
The caller establishes the physical context and variable domain.

General nonlinear verification, explicit tensor proofs, joint convexity,
automatic feasibility checks and validated counterexamples are outside
the current scope. See [conservation verification](conservation-verification.md)
for the separate proof method and budgets.

For reusable properties independent of field names, see [physical theories](physical-theories.md).
The [elastic rod](verified-elastic-rod.md) combines several properties,
deliberate errors and a spatial solve.

## Soundness and scope

Verification is conditional on the declared physical applicability,
independent coordinates and explicit domain assumptions. A proof of a
necessary property is not a proof that the entire model is physically
correct or has a feasible solution. For example, consistently scaling
both Newtonian particle kinetic energy and momentum by the same factor
satisfies the current mechanics properties but gives incorrect magnitudes.
Additional constitutive expectations are needed to detect this case.

Gradients derived from other model equations are not currently independent
verification evidence. Source provenance is retained before gradient
resolution. Scalar property expansion conservatively excludes implementations
with model-dependent derivatives; conservation discovery skips those rows.
A fixed-boundary derivative of an independently specified expression using
only its explicit independent coordinates needs no other model equation and
remains eligible for polynomial verification. Automatic gradient boundaries
remain unsupported for verification.
Point and local-coordinate certificates require complete supported
equation coverage. These restrictions do not affect numerical solving.
