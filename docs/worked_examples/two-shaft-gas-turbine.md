# Two-shaft gas turbine

Reuse a compressor and a turbine model to calculate useful shaft power.
Then reverse the calculation: find the compressor efficiency required for
a specified power demand.

```mermaid
flowchart TD
    inlet["Inlet"] --> lpc["LP compressor"]
    lpc --> hpc["HP compressor"]
    hpc --> heat["Heat addition"]
    heat --> hpt["HP turbine"]
    hpt --> lpt["LP turbine"]
    lpt --> exhaust["Exhaust"]

    hpt -. "drives" .-> hpc
    lpt -. "drives" .-> lpc
    lpt -. "useful output" .-> output["Output shaft"]
```

The high-pressure (HP) turbine drives the HP compressor; the low-pressure
(LP) turbine drives the LP compressor and an external load. Shaft power
is useful specific work (J/kg) multiplied by mass flow (kg/s).

**Assumptions:** constant specific heat and ratio of specific heats, negligible
fuel mass addition, supplied compressor pressure ratios and efficiencies,
and supplied shaft efficiencies. There is no turbine pressure or nozzle
model; core exit temperature is a specified operating boundary.

<!-- markdown-exec: hidden setup -->

```python exec="on" session="turbomachinery"
import matplotlib

# markdown-exec runs code in a worker thread.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from bilt import Quantity
from bilt.units import UNITLESS, absolute_kelvin, kelvin, kilogram, kilojoule, kilowatt, megawatt, second


from runpy import run_path

helpers = run_path("scripts/docs_examples.py")
load_model = helpers["load_model"]
render_plot = helpers["render_plot"]
```

## 1. Define component physics

A compressor uses a pressure ratio and efficiency to relate temperatures;
a turbine extracts work from the temperature drop. Absolute temperatures
and temperature differences carry different dimensional annotations.

<!-- model-source: start -->

```python exec="off"
from typing import Annotated

from bilt import Implementation, Interface, Quantity, equation, field, system
from bilt.units import UNITLESS, absolute_kelvin, kelvin, kilogram, kilojoule, kilowatt, megawatt, second
from bilt.units.dimensions import ABSOLUTE, DIMENSIONLESS, ENERGY, MASS, TEMPERATURE, TIME


AbsoluteTemperature = Annotated[Quantity, TEMPERATURE, ABSOLUTE]
SpecificHeat = Annotated[Quantity, ENERGY / (MASS * TEMPERATURE)]
SpecificWork = Annotated[Quantity, ENERGY / MASS]
MassFlow = Annotated[Quantity, MASS / TIME]
Power = Annotated[Quantity, ENERGY / TIME]
Ratio = Annotated[Quantity, DIMENSIONLESS]


@system
class Compressor(metaclass=Interface):
    inlet_temperature: AbsoluteTemperature = field()
    outlet_temperature: AbsoluteTemperature = field()
    pressure_ratio: Ratio = field()
    isentropic_efficiency: Ratio = field()
    gamma: Ratio = field()
    specific_heat: SpecificHeat = field()
    specific_work: SpecificWork = field()


@equation
def compressor_temperature_relation(
    inlet_temperature: AbsoluteTemperature,
    outlet_temperature: AbsoluteTemperature,
    pressure_ratio: Ratio,
    isentropic_efficiency: Ratio,
    gamma: Ratio,
) -> bool:
    return (outlet_temperature - inlet_temperature) * isentropic_efficiency == (
        inlet_temperature - (0.0 * absolute_kelvin)
    ) * (pressure_ratio ** ((gamma - 1.0) / gamma) - 1.0)


@equation
def compressor_work_relation(
    specific_work: SpecificWork,
    specific_heat: SpecificHeat,
    inlet_temperature: AbsoluteTemperature,
    outlet_temperature: AbsoluteTemperature,
) -> bool:
    return specific_work == specific_heat * (outlet_temperature - inlet_temperature)


compressor_model = Implementation(
    Compressor,
    [
        compressor_temperature_relation,
        compressor_work_relation,
    ],
)


@system
class Turbine(metaclass=Interface):
    inlet_temperature: AbsoluteTemperature = field()
    outlet_temperature: AbsoluteTemperature = field()
    specific_heat: SpecificHeat = field()
    specific_work: SpecificWork = field()


@equation
def turbine_work_relation(
    specific_work: SpecificWork,
    specific_heat: SpecificHeat,
    inlet_temperature: AbsoluteTemperature,
    outlet_temperature: AbsoluteTemperature,
) -> bool:
    return specific_work == specific_heat * (inlet_temperature - outlet_temperature)


turbine_model = Implementation(
    Turbine,
    [turbine_work_relation],
)
```

## 2. Assemble the core

Expose the gas-path temperatures, component work, operating conditions and
shaft power on the parent interface.

```python exec="off"
@system
class TwoShaftCore(metaclass=Interface):
    # Gas-path temperatures.
    inlet_temperature: AbsoluteTemperature = field()
    low_pressure_compressor_exit_temperature: AbsoluteTemperature = field()
    high_pressure_compressor_exit_temperature: AbsoluteTemperature = field()
    turbine_inlet_temperature: AbsoluteTemperature = field()
    high_pressure_turbine_exit_temperature: AbsoluteTemperature = field()
    exit_temperature: AbsoluteTemperature = field()

    # Compressor design assumptions.
    low_pressure_compressor_pressure_ratio: Ratio = field()
    high_pressure_compressor_pressure_ratio: Ratio = field()
    low_pressure_compressor_efficiency: Ratio = field()
    high_pressure_compressor_efficiency: Ratio = field()

    # Shared fluid properties.
    gamma: Ratio = field()
    specific_heat: SpecificHeat = field()

    # Shaft efficiencies.
    low_pressure_shaft_efficiency: Ratio = field()
    high_pressure_shaft_efficiency: Ratio = field()

    # Coupling values used by the two shaft balances.
    low_pressure_compressor_work: SpecificWork = field()
    high_pressure_compressor_work: SpecificWork = field()
    high_pressure_turbine_work: SpecificWork = field()
    low_pressure_turbine_work: SpecificWork = field()

    # Useful LP-shaft output.
    shaft_output_work: SpecificWork = field()
    mass_flow: MassFlow = field()
    shaft_power: Power = field()
```

### Connect compressors

The equations connect each compressor's ports to parent values, including the
LP compressor outlet as the HP compressor inlet.

```python exec="off"
@equation
def low_pressure_compressor_inlet_connection(
    inlet_temperature: AbsoluteTemperature,
    low_pressure_compressor: Compressor,
) -> bool:
    return inlet_temperature == low_pressure_compressor.inlet_temperature


@equation
def low_pressure_compressor_exit_connection(
    low_pressure_compressor_exit_temperature: AbsoluteTemperature,
    low_pressure_compressor: Compressor,
) -> bool:
    return low_pressure_compressor_exit_temperature == low_pressure_compressor.outlet_temperature


@equation
def low_pressure_compressor_pressure_ratio_connection(
    low_pressure_compressor_pressure_ratio: Ratio,
    low_pressure_compressor: Compressor,
) -> bool:
    return low_pressure_compressor_pressure_ratio == low_pressure_compressor.pressure_ratio


@equation
def low_pressure_compressor_efficiency_connection(
    low_pressure_compressor_efficiency: Ratio,
    low_pressure_compressor: Compressor,
) -> bool:
    return low_pressure_compressor_efficiency == low_pressure_compressor.isentropic_efficiency


@equation
def low_pressure_compressor_gamma_connection(
    gamma: Ratio,
    low_pressure_compressor: Compressor,
) -> bool:
    return gamma == low_pressure_compressor.gamma


@equation
def low_pressure_compressor_specific_heat_connection(
    specific_heat: SpecificHeat,
    low_pressure_compressor: Compressor,
) -> bool:
    return specific_heat == low_pressure_compressor.specific_heat


@equation
def low_pressure_compressor_work_connection(
    low_pressure_compressor_work: SpecificWork,
    low_pressure_compressor: Compressor,
) -> bool:
    return low_pressure_compressor_work == low_pressure_compressor.specific_work


@equation
def high_pressure_compressor_inlet_connection(
    low_pressure_compressor_exit_temperature: AbsoluteTemperature,
    high_pressure_compressor: Compressor,
) -> bool:
    return low_pressure_compressor_exit_temperature == high_pressure_compressor.inlet_temperature


@equation
def high_pressure_compressor_exit_connection(
    high_pressure_compressor_exit_temperature: AbsoluteTemperature,
    high_pressure_compressor: Compressor,
) -> bool:
    return high_pressure_compressor_exit_temperature == high_pressure_compressor.outlet_temperature


@equation
def high_pressure_compressor_pressure_ratio_connection(
    high_pressure_compressor_pressure_ratio: Ratio,
    high_pressure_compressor: Compressor,
) -> bool:
    return high_pressure_compressor_pressure_ratio == high_pressure_compressor.pressure_ratio


@equation
def high_pressure_compressor_efficiency_connection(
    high_pressure_compressor_efficiency: Ratio,
    high_pressure_compressor: Compressor,
) -> bool:
    return high_pressure_compressor_efficiency == high_pressure_compressor.isentropic_efficiency


@equation
def high_pressure_compressor_gamma_connection(
    gamma: Ratio,
    high_pressure_compressor: Compressor,
) -> bool:
    return gamma == high_pressure_compressor.gamma


@equation
def high_pressure_compressor_specific_heat_connection(
    specific_heat: SpecificHeat,
    high_pressure_compressor: Compressor,
) -> bool:
    return specific_heat == high_pressure_compressor.specific_heat


@equation
def high_pressure_compressor_work_connection(
    high_pressure_compressor_work: SpecificWork,
    high_pressure_compressor: Compressor,
) -> bool:
    return high_pressure_compressor_work == high_pressure_compressor.specific_work
```

### Connect turbines

The HP turbine outlet feeds the LP turbine. The exit temperature determines
the remaining expansion in this simplified model.

```python exec="off"
@equation
def high_pressure_turbine_inlet_connection(
    turbine_inlet_temperature: AbsoluteTemperature,
    high_pressure_turbine: Turbine,
) -> bool:
    return turbine_inlet_temperature == high_pressure_turbine.inlet_temperature


@equation
def high_pressure_turbine_exit_connection(
    high_pressure_turbine_exit_temperature: AbsoluteTemperature,
    high_pressure_turbine: Turbine,
) -> bool:
    return high_pressure_turbine_exit_temperature == high_pressure_turbine.outlet_temperature


@equation
def low_pressure_turbine_inlet_connection(
    high_pressure_turbine_exit_temperature: AbsoluteTemperature,
    low_pressure_turbine: Turbine,
) -> bool:
    return high_pressure_turbine_exit_temperature == low_pressure_turbine.inlet_temperature


@equation
def core_exit_connection(
    exit_temperature: AbsoluteTemperature,
    low_pressure_turbine: Turbine,
) -> bool:
    return exit_temperature == low_pressure_turbine.outlet_temperature


@equation
def high_pressure_turbine_specific_heat_connection(
    specific_heat: SpecificHeat,
    high_pressure_turbine: Turbine,
) -> bool:
    return specific_heat == high_pressure_turbine.specific_heat


@equation
def low_pressure_turbine_specific_heat_connection(
    specific_heat: SpecificHeat,
    low_pressure_turbine: Turbine,
) -> bool:
    return specific_heat == low_pressure_turbine.specific_heat


@equation
def high_pressure_turbine_work_connection(
    high_pressure_turbine_work: SpecificWork,
    high_pressure_turbine: Turbine,
) -> bool:
    return high_pressure_turbine_work == high_pressure_turbine.specific_work


@equation
def low_pressure_turbine_work_connection(
    low_pressure_turbine_work: SpecificWork,
    low_pressure_turbine: Turbine,
) -> bool:
    return low_pressure_turbine_work == low_pressure_turbine.specific_work
```

### Balance the shafts

Useful work is the LP turbine work after shaft losses and compressor demand.
The HP shaft transfers work only to its compressor.

```mermaid
flowchart LR
    turbine["LP turbine work"] --> efficiency["LP shaft efficiency"]
    efficiency --> available["Work available on LP shaft"]
    available --> compressor["LP compressor requirement"]
    available --> output["Useful output work"]
```

```python exec="off"
@equation
def high_pressure_shaft_balance(
    high_pressure_compressor_work: SpecificWork,
    high_pressure_turbine_work: SpecificWork,
    high_pressure_shaft_efficiency: Ratio,
) -> bool:
    return high_pressure_compressor_work == high_pressure_shaft_efficiency * high_pressure_turbine_work


@equation
def low_pressure_shaft_balance(
    low_pressure_compressor_work: SpecificWork,
    low_pressure_turbine_work: SpecificWork,
    low_pressure_shaft_efficiency: Ratio,
    shaft_output_work: SpecificWork,
) -> bool:
    return low_pressure_shaft_efficiency * low_pressure_turbine_work == low_pressure_compressor_work + shaft_output_work


@equation
def shaft_power_relation(
    shaft_output_work: SpecificWork,
    mass_flow: MassFlow,
    shaft_power: Power,
) -> bool:
    return shaft_power == shaft_output_work * mass_flow
```

### Choose implementations

Both compressors reuse the compressor physics; both turbines reuse the turbine
physics. The connections and shaft balances define the larger system.

```python exec="off"
core_model = Implementation(
    TwoShaftCore,
    [
        low_pressure_compressor_inlet_connection,
        low_pressure_compressor_exit_connection,
        low_pressure_compressor_pressure_ratio_connection,
        low_pressure_compressor_efficiency_connection,
        low_pressure_compressor_gamma_connection,
        low_pressure_compressor_specific_heat_connection,
        low_pressure_compressor_work_connection,
        high_pressure_compressor_inlet_connection,
        high_pressure_compressor_exit_connection,
        high_pressure_compressor_pressure_ratio_connection,
        high_pressure_compressor_efficiency_connection,
        high_pressure_compressor_gamma_connection,
        high_pressure_compressor_specific_heat_connection,
        high_pressure_compressor_work_connection,
        high_pressure_turbine_inlet_connection,
        high_pressure_turbine_exit_connection,
        high_pressure_turbine_specific_heat_connection,
        high_pressure_turbine_work_connection,
        low_pressure_turbine_inlet_connection,
        core_exit_connection,
        low_pressure_turbine_specific_heat_connection,
        low_pressure_turbine_work_connection,
        high_pressure_shaft_balance,
        low_pressure_shaft_balance,
        shaft_power_relation,
    ],
    internal_implementations={
        "low_pressure_compressor": compressor_model,
        "high_pressure_compressor": compressor_model,
        "high_pressure_turbine": turbine_model,
        "low_pressure_turbine": turbine_model,
    },
)
```

<!-- model-source: end -->

<!-- markdown-exec: hidden setup -->

```python exec="on" session="turbomachinery"
model_module = load_model(
    "docs/worked_examples/two-shaft-gas-turbine.md",
)

TwoShaftCore = model_module.TwoShaftCore
core_model = model_module.core_model
```

## 3. Calculate shaft power

Use a common operating point for the forward and inverse requests. Supply
HP compressor efficiency for the forward calculation.

```python exec="on" source="above" session="turbomachinery"
operating_conditions = {
    "inlet_temperature": 288.0 * absolute_kelvin,
    "low_pressure_compressor_pressure_ratio": 2.0 * UNITLESS,
    "high_pressure_compressor_pressure_ratio": 6.0 * UNITLESS,
    "low_pressure_compressor_efficiency": 0.88 * UNITLESS,
    "turbine_inlet_temperature": 1450.0 * absolute_kelvin,
    "exit_temperature": 1000.0 * absolute_kelvin,
    "low_pressure_shaft_efficiency": 0.99 * UNITLESS,
    "high_pressure_shaft_efficiency": 0.99 * UNITLESS,
    "gamma": 1.4 * UNITLESS,
    "specific_heat": 1.005 * kilojoule / (kilogram * kelvin),
    "mass_flow": 20.0 * kilogram / second,
}

baseline = TwoShaftCore(**operating_conditions, high_pressure_compressor_efficiency=0.86 * UNITLESS)

with core_model:
    low_pressure_compressor_exit = baseline.low_pressure_compressor_exit_temperature
    high_pressure_compressor_exit = baseline.high_pressure_compressor_exit_temperature
    high_pressure_turbine_exit = baseline.high_pressure_turbine_exit_temperature

    low_pressure_compressor_work = baseline.low_pressure_compressor_work
    low_pressure_turbine_work = baseline.low_pressure_turbine_work
    shaft_output_work = baseline.shaft_output_work
    shaft_power = baseline.shaft_power

print(f"LP compressor exit: {low_pressure_compressor_exit.convert_to(absolute_kelvin).value:.1f} K")
print(f"HP compressor exit: {high_pressure_compressor_exit.convert_to(absolute_kelvin).value:.1f} K")
print(f"HP turbine exit:    {high_pressure_turbine_exit.convert_to(absolute_kelvin).value:.1f} K")
print(f"Core exit:          {baseline.exit_temperature.convert_to(absolute_kelvin).value:.1f} K")
print()
print(f"Useful shaft work:  {shaft_output_work.convert_to(kilojoule / kilogram).value:.1f} kJ/kg")
print(f"Useful shaft power: {shaft_power.convert_to(megawatt).value:.2f} MW")
```

At 86% HP compressor efficiency, the model produces approximately 94.7 kJ/kg
of useful work, or 1.89 MW at 20 kg/s. Bilt returns coherent SI units;
convert to engineering units for presentation.

```python exec="on" html="on" source="above" session="turbomachinery"
station_names = [
    "Inlet",
    "LP compressor",
    "HP compressor",
    "Turbine inlet",
    "HP turbine",
    "Core exit",
]

station_temperature_readings = [
    baseline.inlet_temperature,
    low_pressure_compressor_exit,
    high_pressure_compressor_exit,
    baseline.turbine_inlet_temperature,
    high_pressure_turbine_exit,
    baseline.exit_temperature,
]

station_temperatures = [reading.convert_to(absolute_kelvin).value for reading in station_temperature_readings]

plt.plot(
    np.arange(len(station_names)),
    station_temperatures,
    marker="o",
)
plt.xticks(
    np.arange(len(station_names)),
    station_names,
    rotation=25,
    ha="right",
)
plt.ylabel("Temperature (K)")
plt.title("Temperature through the two-shaft core")
print(render_plot())
```

```python exec="on" html="on" source="above" session="turbomachinery"
usable_low_pressure_turbine_work = baseline.low_pressure_shaft_efficiency * low_pressure_turbine_work

plt.bar(
    ["LP shaft"],
    [low_pressure_compressor_work.convert_to(kilojoule / kilogram).value],
    label="LP compressor",
)
plt.bar(
    ["LP shaft"],
    [shaft_output_work.convert_to(kilojoule / kilogram).value],
    bottom=[low_pressure_compressor_work.convert_to(kilojoule / kilogram).value],
    label="Useful output",
)
plt.axhline(
    usable_low_pressure_turbine_work.convert_to(kilojoule / kilogram).value,
    linestyle="--",
    label="Usable turbine work",
)
plt.ylabel("Specific work (kJ/kg)")
plt.title("How LP turbine work is used")
plt.legend()
print(render_plot())
```

## 4. Invert the calculation

Instead of supplying HP compressor efficiency, specify 2 MW of shaft power.
The same model determines the required efficiency without rearranging its
equations manually.

```python exec="on" source="above" session="turbomachinery"
inverse_case = TwoShaftCore(**operating_conditions, shaft_power=2000.0 * kilowatt)

with core_model:
    required_high_pressure_compressor_efficiency = inverse_case.high_pressure_compressor_efficiency

print(
    f"Required HP compressor efficiency: {required_high_pressure_compressor_efficiency.convert_to(UNITLESS).value:.3f}"
)
```

The result is approximately 87.7%. The requested power fixes the required
specific work; the shaft balances and compressor relationship determine the
efficiency. The pressure-ratio exponent remains in its normal direction.

```mermaid
flowchart TB
    power["Required shaft power (2 MW)"] --> output["Required output work"]
    flow["Mass flow (20 kg/s)"] --> output

    output --> lpbal["LP shaft balance"]
    lpc["LP compressor work"] --> lpbal

    lpbal --> lptwork["Required LP turbine work"]
    lptwork --> lpt["LP turbine"]
    exhaust["Core exit (1000 K)"] --> lpt

    lpt --> hptexit["HP turbine exit temperature"]
    hptexit --> hpt["HP turbine"]
    tit["Turbine inlet (1450 K)"] --> hpt

    hpt --> hpwork["HP turbine work"]
    hpwork --> hpbal["HP shaft balance"]
    hpbal --> hpcwork["Available HP compressor work"]

    hpcwork --> hpcout["Required HP compressor outlet temperature"]
    hpcout --> compressor["HP compressor equation"]
    pr["Pressure ratio (6)"] --> compressor
    compressor --> efficiency["Required HP compressor efficiency"]
```

## 5. Sweep the power requirement

Reuse the same operating conditions to calculate efficiency across a range of
power demands. The relationship is nonlinear, but each request can be
decomposed into supported individual calculations; no general nonlinear
coupled solver is needed.

```python exec="on" source="above" session="turbomachinery"
required_powers_mw = np.linspace(0.5, 2.8, 24)
required_high_pressure_compressor_efficiencies = []

for required_power_mw in required_powers_mw:
    core = TwoShaftCore(**operating_conditions, shaft_power=float(required_power_mw) * megawatt)

    with core_model:
        required_high_pressure_compressor_efficiencies.append(
            core.high_pressure_compressor_efficiency.convert_to(UNITLESS).value
        )
```

```python exec="on" html="on" source="above" session="turbomachinery"
plt.plot(
    required_powers_mw,
    required_high_pressure_compressor_efficiencies,
    marker="o",
)
plt.axhline(
    1.0,
    linestyle="--",
    label="100% efficiency",
)
plt.xlabel("Required shaft power (MW)")
plt.ylabel("Required HP compressor efficiency")
plt.title("Inverse design: compressor efficiency required for shaft power")
plt.legend()
print(render_plot())
```

Points requiring efficiency above 100% are not physically achievable under
these assumptions. Try changing mass flow, pressure ratio, or the turbine
inlet temperature to explore the design space.

**Key point:** component equations are reusable in both forward and inverse
calculations; the supplied inputs determine the direction.

## 14. Close the loop with recuperation

The [recuperated gas turbine](recuperated-gas-turbine.md) extends this same
core with exhaust heat recovery and demonstrates a genuine coupled linear
solve across child systems.

[Systems of systems](../guide/systems-of-systems.md) · [Coupled systems](../guide/coupled-systems.md)
