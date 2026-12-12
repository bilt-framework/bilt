# Physical theories (preview)

Reuse mathematical expectations across models whose field names differ.
A physical theory describes the relevant quantities and assumptions.
Bilt matches the theory to a selected part of a model and checks the
properties without changing its equations.

## Example: Newtonian particle mechanics

The mechanics library relates mass, velocity, kinetic energy and momentum.
The model below calls velocity `speed`. Its quantity kind (physical
meaning), not its field name, enables matching.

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

The assertions confirm the physical context; they are not deductions from
equations. Select a scope containing quantities for one physical entity and
declare its independent variables. The nonnegative mass assumption comes
from the theory and makes the proofs conditional.

## Describe physical quantities

A `QuantityKind` identifies what a quantity represents and supplies its
dimension. Kinetic and elastic energy, for example, have the same dimension
but different meanings.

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

A kind has a namespaced name. You may also specify its dimension explicitly
if it agrees with the kind. Ordinary dimension-only annotations remain valid.
Kinds do not change dimensional compatibility or numerical solving.

## Define reusable properties

Use the same quantity kinds in annotations and in property declarations.
For example, a custom theory can describe kinetic energy independently of
a model's field names. An annotation can reuse a named kind as
`Annotated[Quantity, KINETIC_ENERGY]`.

```python exec="off"
from bilt.units.dimensions import ENERGY, LENGTH, MASS, TIME
from bilt.verification.properties import BoundaryValue, Convexity, DifferentialIdentity, NonNegative, QuantityKind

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

These declarations are expectations, not equations or assumptions, and can
be constructed without opt-in. Construct custom theories with
`PhysicalTheory`, `ApplicabilityCondition` and `CoordinateSign` from
`bilt.verification.properties`.

## Select a theory and interpret the report

Call `verify(implementation, theory=..., scope=..., independent=..., assertions=..., preview=True)`.
The experimental `bilt.physics.mechanics` library provides
`newtonian_mechanics` and `linear_elasticity`.

Pass `counterexamples=True` to search unresolved matched properties for
validated conditional violations. Unmatched or inapplicable properties are
not searched. The search result is retained in `result.verification.counterexample`.

The report retains every theory property. In addition to the
[ordinary verification statuses](property-declarations.md), it can report:

| Status | Meaning |
| --- | --- |
| `unmatched` | A required quantity is absent or ambiguous |
| `not_applicable` | A required physical condition was explicitly rejected |
| `unknown` | Applicability is unresolved or the mathematics could not be checked |

Quantity kinds do not establish that fields refer to the same object,
reference frame, physical regime or admissible domain. Theory selection
and applicability are explicit. The underlying
[scalar verification limitations](property-declarations.md) still apply.


## Thermodynamics

The experimental `bilt.physics.thermodynamics` module provides scoped,
necessary properties rather than a complete constitutive library.

| Theory | Expectation |
| --- | --- |
| `steady_mass_balance` | Total mass inflow equals total outflow without accumulation |
| `steady_energy_balance` | Total energy input equals useful output plus accounted losses |
| `entropy_admissibility` | Total irreversible entropy generation is nonnegative |
| `conversion_efficiency` | Useful output divided by total energy input lies between zero and one |
| `enthalpy_identities` | Specific enthalpy derivatives with respect to specific entropy and pressure equal temperature and specific volume |

Aggregate inlet and outlet roles explicitly; individual streams are not
automatically summed by semantic matching. The energy theory requires
complete, non-overlapping accounting of all transfers, including work,
heat and flow energy as applicable. Efficiency bounds do not apply to
a heat-pump coefficient of performance. These theories do not establish
the efficiency definition or compute entropy generation from other fields.

The enthalpy identities apply to simple compressible equilibrium states
with fixed composition. Temperature and pressure use coherent magnitudes referenced to absolute
zero temperature and zero pressure, represented with ordinary scalar quantities
(e.g. `kelvin`, not affine `absolute_kelvin` annotations). Specific
quantities share a mass basis. General equations of state, nonlinear
thermodynamic stability and strict positivity domains are not yet verified.
The caller must establish applicability and admissibility of the state.


## Identify constitutive coefficients from a physical theory

`identify_theory` applies the same semantic quantity matching and explicit
applicability assessment as `verify`, then identifies coefficients of a
supplied polynomial model family rather than checking one fixed model.

```python exec="off"
from bilt.verification import identify_theory

report = identify_theory(
    implementation,
    theory=newtonian_mechanics,
    scope=frozenset({"mass", "speed", "energy", "momentum"}),
    parameters=frozenset({"a", "b"}),
    independent=frozenset({"mass", "speed"}),
    assertions={condition.key: True for condition in newtonian_mechanics.conditions},
    preview=True,
)
```

Here the caller supplies a parameterised implementation and confirms the
physical context. The coefficient fields need not have semantic kinds.
They are held fixed while differentiating the independent state coordinates.
Unresolved or rejected applicability, missing or ambiguous roles and
unresolved state sign assumptions prevent identification. The complete
implementation, not merely the selected semantic scope, must be a supported
local polynomial family.

The report retains the theory binding and, when possible, the
[constitutive identification report](constitutive-identification.md).
The report separates exact equality solutions from sufficient sign
certificates and unchecked properties. See the [theory notes](verification-theory.md)
for the distinction between identification and physical admissibility.
