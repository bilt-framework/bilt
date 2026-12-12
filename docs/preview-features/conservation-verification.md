# Verifying conservation laws (preview)

Check whether an expected conservation law follows from model equations,
without running a simulation. Bilt can also discover candidate relationships
between boundary quantities and assess a law at a numerical operating point.
Enable `mathematical_verification` with a preview context or `preview=True`.

## Example: electrothermal energy balance

Electrical input power should equal useful heat plus heat loss. An
incorrect heat-loss equation can preserve dimensions but violate energy
conservation. The example discovers relationships, checks the expected law
and evaluates its residual for both models.

```python exec="on" source="above"
from typing import Annotated

from bilt import Implementation, Interface, Quantity, equation, field, preview, system
from bilt.units import ampere, fraction, volt, watt
from bilt.units.dimensions import CURRENT, DIMENSIONLESS, POWER, VOLTAGE
from bilt.verification import assess_expected_conservation, discover_conservation, verify_conservation

Voltage = Annotated[Quantity, VOLTAGE]
Current = Annotated[Quantity, CURRENT]
Power = Annotated[Quantity, POWER]
Efficiency = Annotated[Quantity, DIMENSIONLESS]


@system
class Heater(metaclass=Interface):
    voltage: Voltage = field()
    current: Current = field()
    useful_heat: Power = field()
    heat_loss: Power = field()
    efficiency: Efficiency = field()


@equation
def heating(voltage: Voltage, current: Current, useful_heat: Power, efficiency: Efficiency) -> bool:
    return useful_heat == efficiency * voltage * current


@equation
def loss(voltage: Voltage, current: Current, heat_loss: Power, efficiency: Efficiency) -> bool:
    return heat_loss == (1.0 * fraction - efficiency) * voltage * current


@equation
def wrong_loss(voltage: Voltage, current: Current, heat_loss: Power, efficiency: Efficiency) -> bool:
    return heat_loss == 0.5 * (1.0 * fraction - efficiency) * voltage * current


expected: dict[tuple[str, ...], int] = {("current", "voltage"): 1, ("useful_heat",): -1, ("heat_loss",): -1}
inputs = {"voltage": 100.0 * volt, "current": 10.0 * ampere, "efficiency": 0.8 * fraction}

with preview("mathematical_verification"):
    good = discover_conservation(Implementation(Heater, [heating, loss]), dimension=POWER)
    proof = verify_conservation(good, dimension=POWER, coefficients=expected)
    assert proof.status == "proven"
    assert assess_expected_conservation(proof, inputs).status == "satisfied"

    bad = discover_conservation(Implementation(Heater, [heating, wrong_loss]), dimension=POWER)
    check = verify_conservation(bad, dimension=POWER, coefficients=expected)
    assert check.status == "unproven"
    result = assess_expected_conservation(check, inputs)
    assert result.status == "violated"
    assert result.residual is not None
    assert abs(result.residual.convert_to(watt).value - 100.0) < 1e-8
    print(
        f"Correct model: {proof.status}; incorrect model: {result.status}, {result.residual.convert_to(watt).value:.0f} W residual"
    )
```

The expected law is independent of the equations. The correct model has an
exact conservation proof; the incorrect model has a 100 W imbalance at
the chosen operating point.

## Three ways to check a model

| API | Purpose | Result |
| --- | --- | --- |
| `discover_conservation` | Find candidate identities between selected boundary fields | Identities, equation weights, skipped equations |
| `verify_conservation` | Check whether an expected identity follows from the discovered relationships | `proven` or `unproven` |
| `assess_expected_conservation` | Evaluate an expected law at supplied or computed values | `satisfied`, `violated` or `unavailable` |

### API details

- `discover_conservation(implementation, dimension=None, boundary_ports=None, preview=False)`:
  select the physical dimension and boundary fields, or use the default
  dimensioned, relative scalar-compatible fields. Select a boundary to
  eliminate internal fields.
- `verify_conservation(discovery, dimension=..., coefficients=..., preview=False)`:
  coefficient keys are tuples of field names; repetition represents powers.
  Coefficients must be integers or Fractions. The certificate gives exact
  weights for the original equation residuals (left minus right).
- `assess_expected_conservation(verification, inputs, observations=None, compute_missing=True, preview=False)`:
  distinguish supplied, observed and computed values. Observations are not
  passed into the solver. Set `compute_missing=False` to assess without solving.

For signed sums of named quantities, see also the `Conservation` declaration
in [verifying mathematical properties](property-declarations.md).

## How the proof works

Bilt finds exact rational combinations of equation residuals (left minus
right) of the same physical dimension. The returned weights are a proof
certificate. The modeller selects the boundary and physical signs; discovery
alone does not identify physical conservation laws. See the
[theory notes](verification-theory.md#3-conservation-by-linear-algebra).

## Supported cases and limitations

The method supports direct scalar-compatible polynomial equalities, with
degree up to four, 256 terms per polynomial and 32 equations per dimension
group. Unsupported components, dimensionful coefficients, absolute quantities,
explicit tensor domains and budget exclusions are reported. Numerical
assessment is scalar only.

The verifier does not prove conservation across subsystems or tensor
connectivity, handle transient balances automatically, or search arbitrary
polynomial multipliers. A proof assumes the original equations hold where
defined; it does not establish a feasible solution exists.

An unproven law is not necessarily false. A numerical check and a symbolic
proof are distinct kinds of evidence. Supplied observations may not satisfy
all original model equations; a numerical violation alone is not a validated
counterexample.

See the [elastic rod](verified-elastic-rod.md) for local conservation checks
combined with other mathematical properties.
