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

KINETIC_ENERGY = QuantityKind("mechanics.kinetic_energy", ENERGY)
MASS_KIND = QuantityKind("mechanics.mass", MASS)
VELOCITY = QuantityKind("mechanics.velocity", LENGTH / TIME)
MOMENTUM = QuantityKind("mechanics.momentum", MASS * LENGTH / TIME)

KineticEnergy = Annotated[Quantity, ENERGY, KINETIC_ENERGY]
Mass = Annotated[Quantity, MASS, MASS_KIND]
Velocity = Annotated[Quantity, LENGTH / TIME, VELOCITY]
Momentum = Annotated[Quantity, MASS * LENGTH / TIME, MOMENTUM]


@system
class Particle(metaclass=Interface):
    energy: KineticEnergy = field()
    mass: Mass = field()
    velocity: Velocity = field()
    momentum: Momentum = field()
```

A quantity kind is namespaced and requires the annotated dimension to match.
Kinds do not change dimensional compatibility, solving, or the meaning of
an ordinary model equation. Equal dimensions alone do not identify the
physical meaning of a quantity.

## Mathematical expectations

```python exec="off"
from bilt.verification.properties import BoundaryValue, Convexity, DifferentialIdentity, NonNegative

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
graduation. This namespace does not yet provide a public dispatcher for
these properties. The existing
[conservation verification](conservation-verification.md) operations require
explicit `mathematical_verification` opt-in.

Semantic kinds do not establish a shared physical object, reference frame,
regime, admissible domain, independence, or the truth of a property.
These require separate applicability and mathematical evidence.
