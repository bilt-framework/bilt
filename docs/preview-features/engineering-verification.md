# Engineering verification demonstrators

These scalar examples show how to recover relationships from physical laws,
identify missing information and detect errors that dimensional checks miss.
The results are conditional on the chosen physical laws and assumptions.
Run them from a Bilt source checkout with the examples workspace installed
(`uv sync --locked --all-extras --all-groups`).

## Recover relationships from physical constraints

The workspace examples generate bounded dimensionally compatible polynomial
families and identify their coefficients using exact equality constraints.

| Example | Supplied information | Result |
| --- | --- | --- |
| Particle mechanics | Energy derivative equals momentum; momentum derivative equals mass | E = mv²/2, p = mv |
| Uniaxial elasticity | Stress tangent equals modulus; energy derivative equals stress; zero reference values | Stress = modulus × strain; energy density = modulus × strain²/2 |
| Newtonian shear | Stress tangent equals viscosity | Stress = viscosity × shear rate |
| Ohmic resistor | Voltage tangent equals resistance; nonnegative power | Voltage identified; power coefficient remains free |
| Steady thermal link | Heat-flow tangent equals conductance | Heat flow = conductance × temperature difference |

The tangent laws explicitly supply constitutive information; dimensions
and symmetry alone do not determine the numerical multipliers. The elastic
example uses untagged dimensionless scalar strain, not a tensor strain.

```python exec="on" source="above"
from fractions import Fraction

from examples.engineering_verification import mechanics, resistor

solution = mechanics().identification.equality_solution
assert solution is not None
assert solution.particular == (Fraction(1, 2), Fraction(1))

partial = mechanics(complete=False).identification.equality_solution
assert partial is not None
assert partial.status == "underdetermined"

power = resistor().identification.equality_solution
assert power is not None
assert power.status == "underdetermined"
```

The resistor example deliberately leaves out the product law relating power,
voltage and current. Nonnegative power is a sufficient coefficient constraint,
not an equality identifying the missing multiplier.

## Verify correct and incorrect engineering equations

```python exec="on" source="above"
from examples.engineering_models import (
    verify_elasticity,
    verify_resistor,
    verify_resistor_tangent,
    verify_shear,
    verify_thermal_link,
)

assert verify_elasticity().all_proven
assert verify_resistor_tangent().all_proven
assert verify_elasticity(incorrect=True).results[0].status == "disproven"
assert verify_resistor_tangent(incorrect=True).results[0].status == "disproven"

assert verify_shear().all_proven
assert verify_resistor().all_proven
assert verify_thermal_link().all_proven

assert verify_shear(incorrect=True).results[0].status == "disproven"
assert not verify_resistor(incorrect=True).all_proven
assert not verify_thermal_link(incorrect=True).all_proven
```

The model checks use nonnegative dissipation, monotonicity and signed balances.
The elasticity check proves work conjugacy and zero reference values. The
resistor tangent check uses the dependent total resistance of two resistors
in series, so the derivative is compared against independently modelled
resistance. Model-level differential identities currently require a dependent
right-hand quantity, unlike coefficient identification, which accepts an
independent one. All these checks use explicit property declarations without
selecting a physical theory.

The incorrect models reverse a shear law or a signed balance while retaining
dimensional compatibility. An unproven balance is not necessarily a disproof;
only an independently validated admissible counterexample warrants that
status. The electrical and thermal examples represent scalar links, not
complete network proofs. For a spatial elastic example see the
[energy-based elastic rod](verified-elastic-rod.md).

## Reproduce

From the repository root:

```sh
uv run pytest packages/examples/tests/test_engineering_verification.py packages/examples/tests/test_engineering_models.py
```

See [property verification](property-declarations.md),
[constitutive identification](constitutive-identification.md) and the
[theory notes](verification-theory.md) for the methods and their limitations.
