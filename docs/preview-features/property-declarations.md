# Mathematical property declarations (preview)

Bilt separates the physical meaning of a quantity from its dimension and
from the equations defining it. Mathematical expectations can be represented
independently of model equations using the experimental
`bilt.verification.properties` namespace.

## Semantic quantity kinds

```python exec="off"
from typing import Annotated

from bilt import Interface, Quantity, field, system
from bilt.units.dimensions import ENERGY, LENGTH, MASS, TIME
from bilt.verification.properties import QuantityKind

KineticEnergy = Annotated[Quantity, QuantityKind("mechanics.kinetic_energy", ENERGY)]
Mass = Annotated[Quantity, QuantityKind("mechanics.mass", MASS)]
Velocity = Annotated[Quantity, QuantityKind("mechanics.velocity", LENGTH / TIME)]
Momentum = Annotated[Quantity, QuantityKind("mechanics.momentum", MASS * LENGTH / TIME)]


@system
class Particle(metaclass=Interface):
    energy: KineticEnergy = field()
    mass: Mass = field()
    velocity: Velocity = field()
    momentum: Momentum = field()
```

A quantity kind is namespaced and supplies the port's dimension directly.
An explicit dimension is optional; if supplied, it must match the kind.
Dimension-only annotations such as `Annotated[Quantity, ENERGY]` remain valid.
Kinds do not change dimensional compatibility, solving, or the meaning of
an ordinary model equation. Equal dimensions alone do not identify the
physical meaning of a quantity.

## Mathematical expectations

Property templates select semantic kinds rather than Python type aliases.
When a kind is shared between an annotation and a template, it can be
declared once as a named value, e.g. `KineticEnergy = Annotated[Quantity, KINETIC_ENERGY]`.
There is still no need to repeat the dimension in the annotation.

```python exec="off"
from bilt.verification.properties import BoundaryValue, Convexity, DifferentialIdentity, NonNegative

KINETIC_ENERGY = QuantityKind("mechanics.kinetic_energy", ENERGY)
MASS_KIND = QuantityKind("mechanics.mass", MASS)
VELOCITY = QuantityKind("mechanics.velocity", LENGTH / TIME)
MOMENTUM = QuantityKind("mechanics.momentum", MASS * LENGTH / TIME)

properties = (
    DifferentialIdentity(
        KINETIC_ENERGY,
        wrt=VELOCITY,
        equals=MOMENTUM,
        held_constant=(MASS_KIND,),
    ),
    NonNegative(KINETIC_ENERGY),
    Convexity(KINETIC_ENERGY, wrt=(VELOCITY,), held_constant=(MASS_KIND,)),
    BoundaryValue(KINETIC_ENERGY, at=((VELOCITY, 0),), equals=0, held_constant=(MASS_KIND,)),
)
```

The declarations describe expectations, not additional model equations or
assumptions. The same classes may use concrete field names instead of
semantic kinds. The available declarations are:

| Declaration | Meaning |
| --- | --- |
| `DifferentialIdentity` | Partial derivative equals another quantity |
| `NonNegative` | Nonnegative quantity |
| `Bounds` | Inclusive lower and/or upper bound |
| `Monotonicity` | Nondecreasing or nonincreasing in one coordinate |
| `Convexity` | Convex in specified coordinates |
| `BoundaryValue` | Exact value at specified coordinate values |
| `Symmetry` | Invariance under exchange of coordinates |
| `Conservation` | Signed sum of selected quantities vanishes |

Exact numerical values are integers or Fractions in coherent units.

## Scope and opt-in

Importing or constructing these inert preview declarations does not require
an opt-in and does not activate any verification. They may change before
graduation. The public `verify_properties` operation and existing
[conservation verification](conservation-verification.md) operations require
explicit `mathematical_verification` opt-in.

Semantic kinds do not establish a shared physical object, reference frame,
regime, admissible domain, independence, or the truth of a property.
These require separate applicability and mathematical evidence.


## Verify explicitly bound properties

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

The wrong kinetic energy coefficient preserves dimensions, non-negativity
and convexity, but not the differential identity. Each result retains
the requested property, mathematical evidence, independent coordinates,
assumptions and source equation names where available. Status is
`proven`, `different` (formal mismatch), or `unknown`.
A nonempty report with all requested properties proven has
`all_proven=True`; this does not imply overall physical correctness.

The initial model-level verifier is restricted to supported local scalar
polynomial equations with constant-coefficient isolation. The caller
selects independent fields, applicability and assumptions. Properties
not supported by the dispatcher return unknown. Use the separate theory-based API below to bind a selected theory.


## Verify a physical theory

```python exec="on" source="above"
from bilt import Implementation, Interface, equation, field, system
from bilt.physics.mechanics import KineticEnergy, Mass, Momentum, Velocity, newtonian_mechanics
from bilt.verification import verify


@system
class Particle(metaclass=Interface):
    mass: Mass = field()
    speed: Velocity = field()
    energy: KineticEnergy = field()
    momentum: Momentum = field()


@equation
def wrong_energy(mass: Mass, speed: Velocity, energy: KineticEnergy) -> bool:
    return energy == mass * speed**2


@equation
def momentum(mass: Mass, speed: Velocity, momentum: Momentum) -> bool:
    return momentum == mass * speed


report = verify(
    Implementation(Particle, [wrong_energy, momentum]),
    theory=newtonian_mechanics,
    scope=frozenset({"mass", "speed", "energy", "momentum"}),
    independent=frozenset({"mass", "speed"}),
    assertions={
        "mechanics.particle": True,
        "mechanics.scalar_newtonian": True,
        "mechanics.frame": True,
        "mechanics.fixed_mass": True,
    },
    preview=True,
)
assert report.results[0].status == "different"
assert not report.all_proven
```

The assertions are explicit confirmations of the stated physical context,
not deductions from the equations. The nonnegative mass assumption is
conditional. The report retains every theory property, even when its
semantic roles cannot be matched or applicability is unresolved.
`not_applicable` means a contextual requirement was rejected; `unmatched`
means a property role is absent or ambiguous; `unknown` includes unresolved
applicability and unsupported mathematical checks.

The experimental mechanics library also provides `linear_elasticity`
with its own semantic kinds and applicability requirements. Custom theory
libraries can construct `PhysicalTheory`, `ApplicabilityCondition` and
`CoordinateSign` from `bilt.verification.properties`. Select a separate
scope for each physical entity. No automatic theory selection, general
feasibility analysis or validated counterexample generation is performed.

The [verified elastic rod worked example](verified-elastic-rod.md) applies
these checks to the actual local constitutive equation of a spatial model.
