# Compiling a Bilt model with JAX

Run the same engineering model with Python and JAX, then compare cold
compilation and warm execution. The example uses a simplified cruise model
with 262,144 operating conditions and several independent calculation branches.

```mermaid
flowchart TD
    I[Operating conditions] --> A[Atmosphere]
    I --> W[Weight]
    A --> Q[Dynamic pressure]
    W --> L[Lift coefficient]
    Q --> L

    Q --> PD[Parasite drag]
    Q --> ID[Induced drag]
    Q --> CD[Compressibility drag]
    Q --> TD[Trim drag]
    L --> ID
    L --> TD

    PD --> D[Total drag]
    ID --> D
    CD --> D
    TD --> D

    D --> P[Propulsive power]
    A --> P
    P --> F[Fuel flow]

    F --> CO2[CO2]
    F --> NOX[NOx]
    F --> H2O[Water]
    F --> SOOT[Soot]

    CO2 --> C1[CO2 effect]
    NOX --> C2[NOx effect]
    H2O --> C3[Water effect]
    H2O --> C4[Contrail effect]
    SOOT --> C5[Soot effect]
    SOOT --> C4

    C1 --> T[Total climate effect]
    C2 --> T
    C3 --> T
    C4 --> T
    C5 --> T
```

## The model

Each transform describes a small physical relationship. The model is
independent of the ensemble size and backend.

<!-- model-source: aerodynamic-excerpt -->

```python exec="off"
@transform
def dynamic_pressure(density: Density, true_airspeed: Speed) -> Pressure:
    return 0.5 * density * true_airspeed**2


@transform
def induced_drag(
    dynamic_pressure: Pressure,
    wing_area: Area,
    lift_coefficient: Ratio,
    induced_drag_factor: Ratio,
) -> Force:
    return dynamic_pressure * wing_area * induced_drag_factor * lift_coefficient**2
```

The full [model source](#model-source) is below. Quantities carry physical
dimensions; absolute temperatures and temperature offsets are distinct.
Emission rates and the weighted-emission score have units of kg/s.
The score and climate-effect weights are illustrative, not a validated
climate metric or CO₂-equivalent emission rate.

<!-- markdown-exec: hidden setup -->

```python exec="on" session="jax-backend"
from runpy import run_path

load_model = run_path("scripts/docs_examples.py")["load_model"]
model_module = load_model(
    "docs/worked_examples/compiling-a-bilt-model-with-JAX.md",
    blocks=("cruise-definitions", "aerodynamic-excerpt", "cruise-implementation", "hybrid"),
    module_name="jax_backend_cruise",
)

CruiseImpact = model_module.CruiseImpact
cruise_impact = model_module.cruise_impact
HybridModel = model_module.HybridModel
hybrid_model = model_module.hybrid_model
```

## Build a large ensemble

Use a named `scenario` axis for the varying inputs. Scalar aircraft
parameters broadcast across that axis. Reuse the same seeded input factory
for the later size sweep.

```python exec="on" source="above" session="jax-backend"
import numpy as np

from bilt import Quantity, axis, tensor
from bilt.units import UNITLESS, kelvin, kilogram, meter, second

scenario = axis("scenario")


def make_inputs(scenario_count: int):
    rng = np.random.default_rng(42)
    return {
        "altitude": tensor(
            rng.uniform(8_000.0, 12_000.0, scenario_count).astype(np.float32),
            over=scenario,
            unit=meter,
        ),
        "mach": tensor(
            rng.uniform(0.70, 0.88, scenario_count).astype(np.float32),
            over=scenario,
            unit=UNITLESS,
        ),
        "mass": tensor(
            rng.uniform(50_000.0, 80_000.0, scenario_count).astype(np.float32),
            over=scenario,
            unit=kilogram,
        ),
        "temperature_offset": tensor(
            rng.normal(0.0, 8.0, scenario_count).astype(np.float32),
            over=scenario,
            unit=kelvin,
        ),
        "wing_area": (float(np.float32(122.6)) * meter**2),
        "zero_lift_drag_coefficient": (float(np.float32(0.021)) * UNITLESS),
        "induced_drag_factor": (float(np.float32(0.045)) * UNITLESS),
        "propulsive_efficiency": (float(np.float32(0.38)) * UNITLESS),
        "nox_emission_index": (float(np.float32(0.015)) * UNITLESS),
        "soot_emission_index": (float(np.float32(0.00003)) * UNITLESS),
    }


scenario_count = 2**18
inputs = make_inputs(scenario_count)
print(f"Scenarios: **{scenario_count:,}**")
```

## Run with Python and JAX

Only the backend selection changes. Both evaluations use fresh system
instances and the same implementation and input values. Check numerical
agreement in kg/s before comparing performance.

```python exec="on" source="above" session="jax-backend"
from bilt import JAX_BACKEND, PYTHON_BACKEND

with PYTHON_BACKEND, cruise_impact:
    python_result = CruiseImpact(**inputs).total_climate_effect

with JAX_BACKEND, cruise_impact:
    jax_result = CruiseImpact(**inputs).total_climate_effect

print(f"Output shape: `{python_result.values.shape}`")
print(f"Output unit: `{python_result.unit}`")

np.testing.assert_allclose(
    np.asarray(python_result.convert_to(kilogram / second).values),
    np.asarray(jax_result.convert_to(kilogram / second).values),
    rtol=1e-4,
    atol=1e-5,
)

print("Python and JAX results agree.")
```

## Compare Python, cold JAX, and warm JAX

Time evaluation of fresh instances, including validation, unit conversion,
backend execution and output wrapping. Materialise the result before stopping
the clock. Cold JAX clears in-memory caches and disables persistent compilation
caching; warm JAX reuses the compiled calculation. Report medians of five
runs for Python and warm JAX.

```python exec="on" source="above" session="jax-backend"
import statistics
import time

import jax


def time_evaluation(backend, case_inputs):
    model = CruiseImpact(**case_inputs)
    start = time.perf_counter()
    with backend, cruise_impact:
        result = model.total_climate_effect
    np.asarray(result.values)
    return time.perf_counter() - start


def median_time(backend, case_inputs, repeats):
    return statistics.median(time_evaluation(backend, case_inputs) for _ in range(repeats))


python_seconds = median_time(PYTHON_BACKEND, inputs, 5)

persistent_cache_enabled = jax.config.jax_enable_compilation_cache
jax.config.update("jax_enable_compilation_cache", False)

try:
    jax.clear_caches()
    jax_cold_seconds = time_evaluation(JAX_BACKEND, inputs)
    jax_warm_seconds = median_time(JAX_BACKEND, inputs, 5)
finally:
    jax.config.update("jax_enable_compilation_cache", persistent_cache_enabled)

print("| Execution | Time |")
print("| --- | ---: |")
print(f"| Python | {python_seconds * 1e3:.2f} ms |")
print(f"| JAX cold | {jax_cold_seconds * 1e3:.2f} ms |")
print(f"| JAX warm | {jax_warm_seconds * 1e3:.2f} ms |")
print()
print(f"**Warm JAX speed-up: {python_seconds / jax_warm_seconds:.2f}×**")
```

## Try different ensemble sizes

Compare 4,096 to 262,144 scenarios. Perform an untimed JAX warm-up at each
size, then report the median of three fresh evaluations for each backend.

```python exec="on" source="above" session="jax-backend"
print("| Scenarios | Python | JAX warm | Speed-up |")
print("| ---: | ---: | ---: | ---: |")

for exponent in (12, 14, 16, 18):
    scenario_count = 2**exponent
    size_inputs = make_inputs(scenario_count)
    python_seconds = median_time(PYTHON_BACKEND, size_inputs, 3)

    jax.clear_caches()
    time_evaluation(JAX_BACKEND, size_inputs)  # Untimed warm-up
    jax_seconds = median_time(JAX_BACKEND, size_inputs, 3)

    print(
        f"| {scenario_count:,} "
        f"| {python_seconds * 1e3:.2f} ms "
        f"| {jax_seconds * 1e3:.2f} ms "
        f"| {python_seconds / jax_seconds:.2f}× |"
    )
```

Timings depend on the machine, array size and JAX version. Python may be
preferable for small or one-off calculations; warm JAX can amortise the
compilation cost for repeated large evaluations.

## Current workaround: a nested JAX subproblem

Prefer selecting one backend around the complete model. When an incompatible
Python transform must delegate to JAX, a separate implementation can be
evaluated inside it. The following plain-number model is independent of the
cruise physics.

<!-- model-source: hybrid -->

```python exec="off"
@system
class JaxSubproblem(metaclass=Interface):
    value: float = field()
    result: float = field()


@transform
def result(value: float) -> float:
    return value**2 + 2.0 * value + 1.0


jax_subproblem = Implementation(
    JaxSubproblem,
    [result],
)


@system
class HybridModel(metaclass=Interface):
    input_value: float = field()
    output_value: float = field()


@transform
def output_value(input_value: float) -> float:
    from bilt import JAX_BACKEND
    from jax_backend_cruise import JaxSubproblem, jax_subproblem

    value = abs(input_value)

    with JAX_BACKEND, jax_subproblem:
        return JaxSubproblem(value=value).result


hybrid_model = Implementation(
    HybridModel,
    [output_value],
)
```

```python exec="on" session="jax-backend" source="above"
from bilt import PYTHON_BACKEND

model = HybridModel(input_value=-3.0)

with PYTHON_BACKEND, hybrid_model:
    result = model.output_value

print(f"Hybrid result: {result}")
```

For input −3, Python takes the absolute value and the JAX subproblem returns
16. The outer planner cannot inspect the nested computation, so this is an
opaque compatibility boundary, not the preferred modelling approach.

## Model source

The following complete definitions, the aerodynamic excerpt and the hybrid
example above are loaded into a real Python module. The documentation executes
the displayed code, not a separate implementation.

<!-- model-source: cruise-definitions -->

```python exec="off"
"""Models for the Bilt JAX worked example."""

from __future__ import annotations

from typing import Annotated

from bilt import Implementation, Interface, Quantity, field, system, transform

from bilt.units import UNITLESS, absolute_kelvin, joule, kelvin, kilogram, meter, pascal, second
from bilt.units.dimensions import ABSOLUTE, DIMENSIONLESS, ENERGY, FORCE, LENGTH, MASS, TEMPERATURE, TIME


Length = Annotated[Quantity, LENGTH]
Mass = Annotated[Quantity, MASS]
Area = Annotated[Quantity, LENGTH**2]
TemperatureChange = Annotated[Quantity, TEMPERATURE]
AbsoluteTemperature = Annotated[Quantity, TEMPERATURE, ABSOLUTE]
ScalarAbsoluteTemperature = Annotated[Quantity, TEMPERATURE, ABSOLUTE]
Pressure = Annotated[Quantity, FORCE / LENGTH**2]
Density = Annotated[Quantity, MASS / LENGTH**3]
Speed = Annotated[Quantity, LENGTH / TIME]
Force = Annotated[Quantity, FORCE]
Power = Annotated[Quantity, ENERGY / TIME]
MassRate = Annotated[Quantity, MASS / TIME]
Ratio = Annotated[Quantity, DIMENSIONLESS]


@system
class CruiseImpact(metaclass=Interface):
    # Inputs
    altitude: Length = field()
    mach: Ratio = field()
    mass: Mass = field()
    temperature_offset: TemperatureChange = field()
    wing_area: Area = field()
    zero_lift_drag_coefficient: Ratio = field()
    induced_drag_factor: Ratio = field()
    propulsive_efficiency: Ratio = field()
    nox_emission_index: Ratio = field()
    soot_emission_index: Ratio = field()

    # Atmosphere
    temperature: AbsoluteTemperature = field()
    pressure: Pressure = field()
    density: Density = field()
    speed_of_sound: Speed = field()
    true_airspeed: Speed = field()

    # Aerodynamics
    weight: Force = field()
    dynamic_pressure: Pressure = field()
    lift_coefficient: Ratio = field()
    parasite_drag: Force = field()
    induced_drag: Force = field()
    compressibility_drag: Force = field()
    trim_drag: Force = field()
    total_drag: Force = field()

    # Propulsion
    propulsive_power: Power = field()
    fuel_power: Power = field()
    fuel_flow: MassRate = field()

    # Emissions
    co2_rate: MassRate = field()
    water_rate: MassRate = field()
    nox_rate: MassRate = field()
    soot_rate: MassRate = field()

    # Illustrative climate-effect outputs
    co2_effect: MassRate = field()
    water_effect: MassRate = field()
    nox_effect: MassRate = field()
    soot_effect: MassRate = field()
    contrail_effect: MassRate = field()
    total_climate_effect: MassRate = field()


# Atmosphere -----------------------------------------------------------------


@transform
def temperature(altitude: Length, temperature_offset: TemperatureChange) -> AbsoluteTemperature:
    return (288.15 * absolute_kelvin) - (0.0065 * kelvin / meter) * altitude + temperature_offset


@transform
def pressure(temperature: ScalarAbsoluteTemperature) -> Pressure:
    # The empirical reference temperature is 288.15 kelvin.
    return (101325.0 * pascal) * (temperature.convert_to(absolute_kelvin).value / 288.15) ** 5.2561


@transform
def density(pressure: Pressure, temperature: ScalarAbsoluteTemperature) -> Density:
    temperature_scale = temperature.convert_to(absolute_kelvin).value * kelvin
    return pressure / ((287.05 * joule / (kilogram * kelvin)) * temperature_scale)


@transform
def speed_of_sound(temperature: ScalarAbsoluteTemperature) -> Speed:
    temperature_scale = temperature.convert_to(absolute_kelvin).value * kelvin
    speed_squared = 1.4 * (287.05 * joule / (kilogram * kelvin)) * temperature_scale
    return speed_squared.convert_to(meter**2 / second**2).value ** 0.5 * meter / second


@transform
def true_airspeed(mach: Ratio, speed_of_sound: Speed) -> Speed:
    return mach * speed_of_sound


# Aerodynamics ---------------------------------------------------------------


@transform
def weight(mass: Mass) -> Force:
    return mass * (9.80665 * meter / second**2)


@transform
def lift_coefficient(
    weight: Force,
    dynamic_pressure: Pressure,
    wing_area: Area,
) -> Ratio:
    return weight / (dynamic_pressure * wing_area)


@transform
def parasite_drag(
    dynamic_pressure: Pressure,
    wing_area: Area,
    zero_lift_drag_coefficient: Ratio,
) -> Force:
    return dynamic_pressure * wing_area * zero_lift_drag_coefficient


@transform
def compressibility_drag(
    dynamic_pressure: Pressure,
    wing_area: Area,
    mach: Ratio,
) -> Force:
    correction = 0.002 * mach**2 + 0.004 * mach**4
    return dynamic_pressure * wing_area * correction


@transform
def trim_drag(
    dynamic_pressure: Pressure,
    wing_area: Area,
    lift_coefficient: Ratio,
) -> Force:
    return dynamic_pressure * wing_area * 0.0015 * lift_coefficient**2


@transform
def total_drag(
    parasite_drag: Force,
    induced_drag: Force,
    compressibility_drag: Force,
    trim_drag: Force,
) -> Force:
    return parasite_drag + induced_drag + compressibility_drag + trim_drag


# Propulsion -----------------------------------------------------------------


@transform
def propulsive_power(total_drag: Force, true_airspeed: Speed) -> Power:
    return total_drag * true_airspeed


@transform
def fuel_power(
    propulsive_power: Power,
    propulsive_efficiency: Ratio,
) -> Power:
    return propulsive_power / propulsive_efficiency


@transform
def fuel_flow(fuel_power: Power) -> MassRate:
    # Approximate kerosene lower heating value, J/kg.
    return fuel_power / (43_000_000.0 * joule / kilogram)


# Emissions ------------------------------------------------------------------
#
# These four transforms form independent branches from fuel_flow.


@transform
def co2_rate(fuel_flow: MassRate) -> MassRate:
    return 3.16 * fuel_flow


@transform
def water_rate(fuel_flow: MassRate) -> MassRate:
    return 1.23 * fuel_flow


@transform
def nox_rate(fuel_flow: MassRate, nox_emission_index: Ratio) -> MassRate:
    return fuel_flow * nox_emission_index


@transform
def soot_rate(fuel_flow: MassRate, soot_emission_index: Ratio) -> MassRate:
    return fuel_flow * soot_emission_index


# Illustrative climate effects -----------------------------------------------
#
# These are deliberately simple surrogate relationships. They are not intended
# to be scientifically defensible climate metrics.


@transform
def co2_effect(co2_rate: MassRate) -> MassRate:
    return co2_rate


@transform
def water_effect(water_rate: MassRate, altitude: Length) -> MassRate:
    altitude_factor = (0.8 * UNITLESS) + altitude / (50_000.0 * meter)
    return 0.15 * water_rate * altitude_factor


@transform
def nox_effect(
    nox_rate: MassRate,
    altitude: Length,
    temperature: ScalarAbsoluteTemperature,
) -> MassRate:
    altitude_factor = (0.5 * UNITLESS) + altitude / (20_000.0 * meter)
    temperature_factor = 288.15 / temperature.convert_to(absolute_kelvin).value
    return 40.0 * nox_rate * altitude_factor * temperature_factor


@transform
def soot_effect(soot_rate: MassRate, altitude: Length) -> MassRate:
    altitude_factor = (0.5 * UNITLESS) + altitude / (15_000.0 * meter)
    return 1000.0 * soot_rate * altitude_factor


@transform
def contrail_effect(
    water_rate: MassRate,
    soot_rate: MassRate,
    altitude: Length,
    temperature: ScalarAbsoluteTemperature,
) -> MassRate:
    altitude_factor = (altitude / (12_000.0 * meter)) ** 2
    temperature_factor = (288.15 / temperature.convert_to(absolute_kelvin).value) ** 2
    return (
        0.08
        * water_rate
        * ((1.0 * UNITLESS) + (100.0 * second / kilogram) * soot_rate)
        * altitude_factor
        * temperature_factor
    )


@transform
def total_climate_effect(
    co2_effect: MassRate,
    water_effect: MassRate,
    nox_effect: MassRate,
    soot_effect: MassRate,
    contrail_effect: MassRate,
) -> MassRate:
    return co2_effect + water_effect + nox_effect + soot_effect + contrail_effect
```

<!-- model-source: cruise-implementation -->

```python exec="off"
cruise_impact = Implementation(
    CruiseImpact,
    [
        temperature,
        pressure,
        density,
        speed_of_sound,
        true_airspeed,
        weight,
        dynamic_pressure,
        lift_coefficient,
        parasite_drag,
        induced_drag,
        compressibility_drag,
        trim_drag,
        total_drag,
        propulsive_power,
        fuel_power,
        fuel_flow,
        co2_rate,
        water_rate,
        nox_rate,
        soot_rate,
        co2_effect,
        water_effect,
        nox_effect,
        soot_effect,
        contrail_effect,
        total_climate_effect,
    ],
)
```

[Backends](../guide/backends.md) · [Worked examples](../index.md#worked-examples)
