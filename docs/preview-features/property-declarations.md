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
| `disproven` | An opt-in search found a validated conditional counterexample |
| `unknown` | The verifier could not establish the property |

`report.all_proven` is true only for a nonempty report with every property
proven. A mismatch is not a validated counterexample on a feasible physical
domain; an unknown result does not establish a violation. Verification is
explicit and does not automatically block solving.

## Search for counterexamples

Pass `counterexamples=True` to either verification API to search unresolved
properties on a bounded rational grid. The default remains proof-only.
`max_counterexample_points` (default 256) limits the search per residual.
A validated violation changes the status to `disproven`; a failed search
preserves the original status. `symbolic_status` retains the original
symbolic result for searched properties. The `counterexample` record
contains the candidate, validation, examined and rejected counts and
grid exhaustion information. Pointwise checks replay all supported model
equations; derivative checks require a certified local coordinate slice.
Symmetry checks require both points to be feasible. Absence of a witness
does not prove a property, and additional physical restrictions not
represented by the equations and sign assumptions remain caller obligations.

## Supported cases and limitations

Bilt expands dependent quantities into scalar polynomial expressions of
the independent variables and checks identities, signs or derivatives.
Equations must be local scalar-compatible equalities with constant-coefficient
isolation (the unknown being isolated has a constant nonzero coefficient).
The caller establishes the physical context and variable domain.

General nonlinear verification, explicit tensor proofs, joint convexity,
and general feasibility checks are outside the current scope. See [conservation verification](conservation-verification.md)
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

Gradient resolution retains the original derivative expression, independent
coordinates, exact source equation names and symbolic isolation steps.
A gradient-derived equation can participate in verification if those
steps are certified as constant-coefficient polynomial isolations and
the resolved derivative agrees with exact polynomial differentiation.
Unsupported derivations remain unknown when needed for a property; they
are not a reason to reject unrelated certified evidence.

Each property result reports an `evidence_origin` alongside its mathematical
status: `direct_equations`, `gradient_derived`, `by_construction` or
`unavailable`. A proven differential identity explicitly defining its
expected quantity by the same gradient is marked by construction.
`gradient_derivations` records the relevant derivative evidence, including
any original model equation dependencies. Direct equations are not a
guarantee of independently sourced physical data. Proven properties
can still share correlated modelling errors.

Point and local-coordinate certificates require complete supported
equation and gradient derivation coverage. Automatic gradient boundaries
and unsupported or nested derivative expansions remain outside the
current verification subset. These checks do not change numerical solving.


## Constitutive coefficient identification

Use `identify_constitutive` to ask whether equality properties determine
constant coefficients of a supplied polynomial family, instead of checking
a particular numeric model. The model below has two independent coefficient
fields. The energy–momentum identity determines their ratio but does not
determine their absolute magnitudes.

```python exec="on" source="above"
from fractions import Fraction
from typing import Annotated

from bilt import Implementation, Interface, Quantity, equation, field, system
from bilt.physics.mechanics import KineticEnergy, Mass, Momentum, Velocity
from bilt.units.dimensions import DIMENSIONLESS
from bilt.verification import identify_constitutive
from bilt.verification.properties import DifferentialIdentity

Coefficient = Annotated[Quantity, DIMENSIONLESS]


@system
class Family(metaclass=Interface):
    m: Mass = field()
    v: Velocity = field()
    a: Coefficient = field()
    b: Coefficient = field()
    e: KineticEnergy = field()
    p: Momentum = field()


@equation
def energy(e: KineticEnergy, a: Coefficient, m: Mass, v: Velocity) -> bool:
    return e == a * m * v**2


@equation
def momentum(p: Momentum, b: Coefficient, m: Mass, v: Velocity) -> bool:
    return p == b * m * v


model = Implementation(Family, [energy, momentum])
identity = DifferentialIdentity("e", "v", "p", ("m",))
options = dict(parameters=frozenset({"a", "b"}), independent=frozenset({"m", "v"}))

report = identify_constitutive(model, (identity,), **options, preview=True)
solution = report.equality_solution
assert solution is not None
assert solution.status == "underdetermined"
assert solution.directions == ((Fraction(1), Fraction(2)),)

inertia = DifferentialIdentity("p", "v", "m", ("m",))
report = identify_constitutive(model, (identity, inertia), **options, preview=True)
solution = report.equality_solution
assert solution is not None
assert solution.status == "identified"
assert solution.particular == (Fraction(1, 2), Fraction(1))
```

Parameters are ordered lexicographically. The exact solution is a particular
coefficient vector plus arbitrary linear combinations of its free directions.
Constraint rows contain coefficients in that order followed by the constant
term. The engine certifies the complete local polynomial model family over
the specified state and parameter boundary before collecting coefficients.

This is equality-only identification **within the supplied family**, not
general constitutive model discovery. The state domain must have nonempty
interior; the caller establishes physical applicability and boundary
admissibility. Differential identities, boundary values, signed conservation and
coordinate-exchange symmetry are processed as equality constraints.
Bounds, nonnegativity, monotonicity and scalar convexity can produce
sufficient affine constraints in `sign_certificates`. State signs may be
supplied through `assumptions`. For each state monomial, a known sign
requires the corresponding signed affine coefficient to be nonnegative;
a monomial of unknown sign is conservatively required to have coefficient
zero. Constraint rows use the equality solution's parameter order and
end with a constant term. These certificates are sufficient, not generally
necessary. Equality degrees of freedom are not reduced by these certificates alone. Unsupported properties remain unchecked.
Conservation requires homogeneous dimensions and explicit signed weights;
exchange symmetry requires equal coordinate dimensions and an admissible
exchange of the state domain. A unique equality
solution does not imply physical admissibility. Nonlinear coefficient
constraints, unsupported model expansions and incomplete equation
coverage return no equality solution and an explanatory reason.


### Joint coefficient region

`assess_coefficient_region(report, preview=True)` combines an existing
identification report's exact equality solution with its sufficient sign
constraints. It substitutes the affine family and uses bounded exact
Fourier–Motzkin elimination to establish feasibility and project the
region onto each original coefficient. A known endpoint of `None` means
unbounded, whereas `known=False` means projection was not completed
within the row budget. The `unique` flag concerns only the certified
region, not the complete set of physically admissible coefficients.

The statuses distinguish `equality_inconsistent`,
`certificate_infeasible`, `feasible` and `unknown`. In particular,
failure to satisfy sufficient sign conditions is not proof that no
physically admissible model exists. Unchecked properties remain unchecked.
No numerical optimisation or model mutation is performed.


### Property independence

`assess_property_independence(report, preview=True)` attributes the exact
equality constraints to each checked property. For a consistent family
it returns the sequential rank gain, whether each property is essential
when all the other properties are retained, and an inclusion-minimal
subset preserving the entire affine equality solution. Subset entries
are zero-based indices into `checked_properties`. It is deterministic,
but does not enumerate all minimal subsets or minimise cardinality.

For the Newtonian example, the energy–momentum identity removes one
degree of freedom, zero energy at rest adds no constraint within the
chosen family, and the inertia identity removes the final degree of
freedom. This is relative to the candidate family, not a claim that the
zero-energy law is redundant in physics. Sign certificates and unchecked
properties do not participate in equality-rank analysis. Inconsistent
families are reported separately; missing provenance produces unknown.


### Reflection parity

`Even("energy", "velocity", ("mass",))` requires invariance under
velocity reversal while mass is held fixed; `Odd("momentum", "velocity",
("mass",))` requires a sign reversal. Both are structured properties,
including semantic quantity-kind selectors. Verification uses exact
polynomial coefficients on an explicit independent boundary. The caller
establishes a reflection-invariant domain; a one-sided sign assumption on
the reflected coordinate leaves the check unknown. A formal mismatch is
not itself a validated counterexample. Opt-in counterexample search independently reconstructs and validates the
original and reflected model points. The reflected point is retained in
`PointCounterexample.reflected`. Constitutive identification uses the same
exact parity residual to constrain coefficients, with one-sided reflection
domains remaining unchecked.


### Generate a dimensionally compatible constitutive basis

The preview basis generator accepts selected relative scalar coordinate
dimensions and a target dimension. It enumerates nonnegative integer
powers with dimensionless unknown coefficients.

```python exec="on" source="above"
from bilt.units.dimensions import ENERGY, LENGTH, MASS, TIME
from bilt.verification import generate_constitutive_basis

basis = generate_constitutive_basis({"m": MASS, "v": LENGTH / TIME}, ENERGY, preview=True)
assert basis.status == "complete"
assert basis.monomials == (("m", "v", "v"),)
```

A repeated coordinate denotes a power; an empty tuple denotes the constant
monomial. The bounded search includes every compatible monomial up to the
selected degree (maximum three, reserving a fourth factor for its unknown
coefficient). It uses exact dimensional products, not numerical matching.
A complete empty basis is distinct from a search that exceeds its budget
and returns unknown. This is only a candidate basis, not a physical law;
the caller chooses the appropriate variables and scalar domain. The synthesis API below identifies coefficients directly in the generated
polynomial family, without constructing a model.


### Identify a generated constitutive family

```python exec="on" source="above"
from fractions import Fraction

from bilt.units.dimensions import ENERGY, LENGTH, MASS, TIME
from bilt.verification import synthesize_constitutive
from bilt.verification.properties import DifferentialIdentity

result = synthesize_constitutive(
    {"m": MASS, "v": LENGTH / TIME},
    {"e": ENERGY, "p": MASS * LENGTH / TIME},
    (
        DifferentialIdentity("e", "v", "p", ("m",)),
        DifferentialIdentity("p", "v", "m", ("m",)),
    ),
    preview=True,
)
solution = result.identification.equality_solution
assert solution is not None
assert solution.particular == (Fraction(1, 2), Fraction(1))
```

The generated terms associate each coefficient name with its output and
monomial. The existing identification, coefficient-region and property
independence analyses apply to the returned identification report. This
is a bounded polynomial family, not general equation discovery. A unique
equality solution does not certify unchecked laws or physical applicability.
Empty bases and exceeded budgets produce unknown identification.
