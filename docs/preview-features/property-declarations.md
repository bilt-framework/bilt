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
| `Even` | Unchanged when a variable changes sign |
| `Odd` | Changes sign when a variable changes sign |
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
| `disproven` | An opt-in search found a validated conditional counterexample |
| `unknown` | The verifier could not establish the property |

`report.all_proven` is true only for a nonempty report with every property
proven. A mismatch is not a validated counterexample on a feasible physical
domain; an unknown result does not establish a violation. Verification is
explicit and does not automatically block solving.

## Search for counterexamples

Set `counterexamples=True` to search for violations on a bounded grid of
rational values. A candidate must be validated against the model and sign
assumptions before it counts as a disproof.

- `max_counterexample_points` limits the search per residual (default 256).
- `symbolic_status` retains the original result when a search is performed.
- `counterexample` records the witness, validation and search counts.

Derivative checks need a certified local coordinate slice; symmetry and
reflection checks validate both points. An exhausted search is not a proof.

## Supported cases

Bilt substitutes dependent quantities into expressions in the independent
variables. The current proof methods require local scalar polynomial
equalities that can be rearranged to isolate a variable with a nonzero
constant coefficient. Differential identities require a dependent quantity
on the right-hand side; derivative roles must cover the independent boundary.

For reflection properties, the domain must allow both signs of the reflected
coordinate. For exchange symmetry, the two coordinates must have compatible
dimensions and an exchange-invariant domain. The caller establishes these
conditions; a conflicting sign assumption leaves the check unknown.

General nonlinear verification, joint convexity, explicit tensor proofs
and general feasibility checks are outside the current scope.

## Understand the evidence

A proof establishes a requested property, not that the model is physically
correct or even that a feasible solution exists. In the particle example,
scaling energy and momentum by the same factor can preserve their
differential identity while making both quantities wrong.

The report's `evidence_origin` distinguishes direct equations, certified
gradient-derived evidence, properties true by construction and unavailable
evidence. A property derived from the same gradient used to define it is
not an independent physical check. The `gradient_derivations` field records
the relevant dependencies. Unsupported automatic or nested gradient
derivations may leave a check unknown.

## Constitutive coefficient identification

To identify unknown coefficients rather than check a fixed model, see
[Identifying constitutive laws](constitutive-identification.md).

For other tasks, see [conservation laws](conservation-verification.md),
[reusable physical theories](physical-theories.md) and
[mathematical theory notes](verification-theory.md).
