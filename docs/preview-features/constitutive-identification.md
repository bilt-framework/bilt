# Identifying constitutive laws (preview)

A constitutive law relates physical quantities, such as stress and strain.
Bilt can determine which coefficients of a bounded polynomial family follow
from specified physical laws. It does not infer the laws themselves.

## Identify coefficients in an existing model

Use `identify_constitutive` to ask whether equality properties determine
constant coefficients of a supplied polynomial family, instead of checking
a particular numeric model. The model below has two independent coefficient
fields. The energy–momentum identity determines their ratio but does not
determine their absolute magnitudes.

```python exec="on" source="above"
from fractions import Fraction
from typing import Annotated

from bilt import Implementation, Interface, Quantity, equation, field, system
from bilt.units.dimensions import DIMENSIONLESS, ENERGY, LENGTH, MASS, TIME
from bilt.verification import identify_constitutive
from bilt.verification.properties import DifferentialIdentity

Coefficient = Annotated[Quantity, DIMENSIONLESS]
Mass = Annotated[Quantity, MASS]
Velocity = Annotated[Quantity, LENGTH / TIME]
KineticEnergy = Annotated[Quantity, ENERGY]
Momentum = Annotated[Quantity, MASS * LENGTH / TIME]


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

The example requires only dimension annotations and explicitly supplied
identities. It uses no predefined physics theory or semantic quantity kind.
The inertia identity is stronger than the momentum monotonicity expectation
in the Newtonian theory template.

The equality solution gives coefficients in lexicographic parameter order.
It consists of a particular vector plus arbitrary combinations of free
directions. An identified solution has no free directions.

| Equality status | Meaning |
| --- | --- |
| `identified` | Exactly one coefficient vector satisfies the checked equalities |
| `underdetermined` | A family of vectors satisfies them |
| `inconsistent` | No vector satisfies them |
| No equality solution | Analysis is unsupported; see the report's reason |

The whole model must be a supported polynomial family over the independent
state and coefficient fields. The state domain must have nonempty interior.
Coefficients are constant during differentiation. Sign constraints are
reported separately and unsupported properties remain unchecked.

Unlike model-level differential verification, coefficient identification
can use an independent state quantity on the right of a differential
identity.

## Additional analyses

### Coefficient bounds

`assess_coefficient_region(report, preview=True)` combines the equality
solution with sufficient sign constraints from bounds, nonnegativity,
monotonicity and scalar convexity. Its results describe a region of
coefficients for which those sign certificates hold.

| Status | Meaning |
| --- | --- |
| `feasible` | The certificate region is nonempty |
| `certificate_infeasible` | No coefficients satisfy these sufficient conditions |
| `equality_inconsistent` | The equalities themselves are inconsistent |
| `unknown` | The analysis could not be completed |

An endpoint of `None` means unbounded when `known=True`; otherwise
projection was not completed. `unique` refers only to the certificate
region. An empty certificate region does not rule out physically admissible
coefficients outside it.

### Which laws are needed?

`assess_property_independence(report, preview=True)` reports how many
coefficient degrees of freedom each checked equality removes, whether
removing it alone enlarges the solution, and one subset that preserves the
whole solution. The subset uses indices into `checked_properties`; no
member can be removed, but it need not have the smallest possible size.

For the particle family, the energy–momentum identity removes one degree of
freedom. Zero energy at rest would add none, because every candidate already
vanishes at rest. The inertia identity removes the final degree of freedom.
This redundancy is relative to the family, not to physics in general.

Sign constraints and unchecked properties do not enter this equality-rank
analysis.

## Generate candidate laws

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
and returns unknown. The caller chooses the variables and scalar domain. The synthesis API
identifies coefficients directly, without constructing a Bilt model.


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

For unrestricted functions, the two derivative identities also permit
integration constants depending on mass. The reference values
\(p(m,0)=E(m,0)=0\) remove that freedom. The generated basis already
excludes these constants.

## Verify the inferred law independently

The following implementation contains only the proposed constitutive
equations. The energy derivative identity is supplied separately as a
claim to verify. The caller establishes that the scalar coordinates
describe one particle in an appropriate inertial frame, with mass fixed
during velocity differentiation. The sign assumption is explicit.

```python exec="on" source="above"
from typing import Annotated

from bilt import Implementation, Interface, Quantity, equation, field, system
from bilt.units.dimensions import ENERGY, LENGTH, MASS, TIME
from bilt.verification import verify_properties
from bilt.verification.properties import DifferentialIdentity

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
    return e == 0.5 * m * v**2


@equation
def momentum(p: Momentum, m: Mass, v: Velocity) -> bool:
    return p == m * v


report = verify_properties(
    Implementation(Particle, [energy, momentum]),
    (DifferentialIdentity("e", "v", "p", ("m",)),),
    independent=frozenset({"m", "v"}),
    assumptions={"m": "nonnegative"},
    preview=True,
)
assert report.all_proven
```

Direct verification does not establish the contextual applicability
conditions or automatically match semantic roles. Use theory binding
when that additional template-based assessment is needed.

See [the theory notes](verification-theory.md) for the mathematics and
[engineering examples](engineering-verification.md) for applications.
