# Conservation verification (preview)

Bilt can discover dimensionally homogeneous scalar polynomial consequences of
ordinary model equations and prove independently specified expected boundary
laws using exact rational combinations of their residuals. Enable the
`mathematical_verification` [preview](preview.md).

## Example: electrothermal energy balance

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

The expected law is not inserted into either model. Both models are
dimensionally consistent; the second underreports the heat loss.

## API

- `discover_conservation(implementation, dimension=None, boundary_ports=None, preview=False)`
  reports candidate identities, boundary fields and skipped equations. Each
  balance has a dimension and an exact identity with polynomial coefficients
  and source-equation weights. By default the boundary contains dimensioned,
  relative scalar-compatible interface fields; specify a subset to eliminate
  internal ports.
- `verify_conservation(discovery, dimension=..., coefficients=..., preview=False)`
  checks an expected law against the discovered span. Monomial keys are tuples
  of field names (repetition represents powers); coefficients must be integers
  or Fractions. The certificate is a mapping of source equation names to exact
  weights multiplying their original left-minus-right residuals. Status is
  `proven` or `unproven`.
- `assess_expected_conservation(verification, inputs, observations=None, compute_missing=True, preview=False)`
  checks the expected law at an operating point, including when unproven.
  Computed, input and observation provenance is reported. Observations are
  not passed into the solver. Set `compute_missing=False` for a no-solve
  assessment. Status is `satisfied`, `violated` or `unavailable`.

## Scope

This first slice uses constant rational combinations of same-dimension
polynomial residuals from direct primitive equalities. It does not search
arbitrary polynomial multipliers or infer the physical boundary, signs,
or missing physical laws. Candidate identities are not necessarily conservation
laws. Float literals are interpreted using their stored decimal spelling.
Proofs are conditional on the original equations and their domains of
definition, not a proof of existence of a feasible operating point.

Limits include polynomial degree four, 256 terms per polynomial and 32
equations per dimension group. Unsupported components, dimensionful
coefficients, absolute quantities, explicit tensor domains and budget
exclusions are reported; pointwise quantity annotations are scalar-compatible
but numerical assessment supports scalar values only. No recursive subsystem
analysis, transient balances, lifted bond certificates or general polynomial
ideal membership in this preview. Failure to prove does not disprove the law;
a numerical check does not establish a symbolic proof or independently
validate every equation.
