# Recuperated gas turbine

Extend the [two-shaft gas turbine](two-shaft-gas-turbine.md) with exhaust
heat recovery. Unlike the forward and inverse core calculations, this
feedback loop requires a simultaneous solve across subsystem boundaries.

The original example supplies both turbine inlet and core exit temperature.

Now suppose we know the fuel heat added per kilogram and the required shaft power instead. An exhaust recuperator uses some of the heat leaving the LP turbine to preheat air entering the combustor.

That gives us a different question:

> What turbine inlet and exhaust temperatures satisfy the power demand and heat input when exhaust heat is recovered?

The component models remain the same. We add a recuperator and connect it to the existing two-shaft core.

```mermaid

flowchart TD

    compressor["HP compressor outlet"] --> cold["Recuperator cold side"]

    cold --> combustor["Combustor: supplied heat input"]

    combustor --> turbines["HP and LP turbines"]

    turbines --> hot["Recuperator hot side"]

    hot --> exhaust["Exhaust to atmosphere"]

    hot -. "recovered heat" .-> cold

    turbines -. "required shaft power" .-> load["External load"]

```

### Why this needs a simultaneous solve

The recuperator's cold-side outlet temperature is:

[

T_{preheat}=T_{compressor}+\varepsilon(T_{exhaust}-T_{compressor})

]

The combustor adds a supplied amount of specific heat input:

[

q_{in}=c_p(T_{turbine}-T_{preheat})

]

The turbine and shaft balances determine the temperature drop needed to produce the required power.

But exhaust temperature now affects preheating. Preheating affects turbine inlet temperature. Turbine inlet temperature affects the exhaust again.

We cannot start by evaluating either child independently from supplied temperatures. Bilt must solve the relationships together.

With specific heat, mass flow, pressure ratios, compressor efficiencies, shaft efficiencies and recuperator effectiveness supplied, these remaining temperature and work relationships are linear. Asking for those coefficients as additional unknowns could make the block nonlinear.

### Keep the engineering assumptions explicit

This remains a low-order steady-state model. We assume:

- constant specific heat and the same heat-capacity rate on both recuperator streams;

- supplied recuperator effectiveness of 0.6;

- negligible fuel mass addition and pressure losses;

- a net combustor heat input of 600 kJ/kg of core flow;

- a required shaft output of 2 MW at 20 kg/s.

Here `core.exit_temperature` is the turbine exit **before** exhaust heat recovery. It is not the exhaust temperature after the recuperator. The heat-input value is net heat delivered to the gas, not a model of fuel chemistry or combustion efficiency.

The recuperator equation describes the cold-side temperature rise. Equal stream heat-capacity rates let us recover the hot-side outlet temperature from the same heat transfer; no turbine pressure or nozzle model is added.

### Add the recuperator and its connections

The following code loads the displayed core model from the preceding example, then adds the recuperator. The original component definitions are reused without duplication.

No solver-selection setup is needed. The default analyser discovers the coupled block; the selected computational backend executes it. The parent interface exposes the known core inputs and the requested temperatures, and equations connect these fields to the child systems.

<!-- markdown-exec: hidden setup -->

```python exec="on" session="recuperation"
from runpy import run_path

import numpy as np

from bilt.units import UNITLESS, absolute_kelvin, kelvin, kilogram, kilojoule, megawatt, second

load_model = run_path("scripts/docs_examples.py")["load_model"]
model_module = load_model("docs/worked_examples/two-shaft-gas-turbine.md")
```

```python exec="on" source="above" session="recuperation"
from bilt import Implementation, Interface, equation, field, system

TwoShaftCore = model_module.TwoShaftCore

AbsoluteTemperature = model_module.AbsoluteTemperature

Ratio = model_module.Ratio

SpecificWork = model_module.SpecificWork

SpecificHeat = model_module.SpecificHeat

MassFlow = model_module.MassFlow

Power = model_module.Power


@system
class Recuperator(metaclass=Interface):
    hot_in: AbsoluteTemperature = field()

    cold_in: AbsoluteTemperature = field()

    cold_out: AbsoluteTemperature = field()

    effectiveness: Ratio = field()


@equation
def recovery(
    hot_in: AbsoluteTemperature, cold_in: AbsoluteTemperature, cold_out: AbsoluteTemperature, effectiveness: Ratio
) -> bool:

    return cold_out == cold_in + effectiveness * (hot_in - cold_in)


@system
class RecuperatedCore(metaclass=Interface):
    inlet_temperature: AbsoluteTemperature = field()
    low_pressure_compressor_pressure_ratio: Ratio = field()
    high_pressure_compressor_pressure_ratio: Ratio = field()
    low_pressure_compressor_efficiency: Ratio = field()
    high_pressure_compressor_efficiency: Ratio = field()
    low_pressure_shaft_efficiency: Ratio = field()
    high_pressure_shaft_efficiency: Ratio = field()
    gamma: Ratio = field()
    specific_heat: SpecificHeat = field()
    mass_flow: MassFlow = field()

    preheated_temperature: AbsoluteTemperature = field()

    heat_input: SpecificWork = field()

    effectiveness: Ratio = field()

    shaft_power: Power = field()

    turbine_inlet_temperature: AbsoluteTemperature = field()

    exit_temperature: AbsoluteTemperature = field()


@equation
def core_inlet_temperature(inlet_temperature: AbsoluteTemperature, core: TwoShaftCore) -> bool:
    return inlet_temperature == core.inlet_temperature


@equation
def core_low_pressure_compressor_pressure_ratio(
    low_pressure_compressor_pressure_ratio: Ratio, core: TwoShaftCore
) -> bool:
    return low_pressure_compressor_pressure_ratio == core.low_pressure_compressor_pressure_ratio


@equation
def core_high_pressure_compressor_pressure_ratio(
    high_pressure_compressor_pressure_ratio: Ratio, core: TwoShaftCore
) -> bool:
    return high_pressure_compressor_pressure_ratio == core.high_pressure_compressor_pressure_ratio


@equation
def core_low_pressure_compressor_efficiency(low_pressure_compressor_efficiency: Ratio, core: TwoShaftCore) -> bool:
    return low_pressure_compressor_efficiency == core.low_pressure_compressor_efficiency


@equation
def core_high_pressure_compressor_efficiency(high_pressure_compressor_efficiency: Ratio, core: TwoShaftCore) -> bool:
    return high_pressure_compressor_efficiency == core.high_pressure_compressor_efficiency


@equation
def core_low_pressure_shaft_efficiency(low_pressure_shaft_efficiency: Ratio, core: TwoShaftCore) -> bool:
    return low_pressure_shaft_efficiency == core.low_pressure_shaft_efficiency


@equation
def core_high_pressure_shaft_efficiency(high_pressure_shaft_efficiency: Ratio, core: TwoShaftCore) -> bool:
    return high_pressure_shaft_efficiency == core.high_pressure_shaft_efficiency


@equation
def core_gamma(gamma: Ratio, core: TwoShaftCore) -> bool:
    return gamma == core.gamma


@equation
def core_specific_heat(specific_heat: SpecificHeat, core: TwoShaftCore) -> bool:
    return specific_heat == core.specific_heat


@equation
def core_mass_flow(mass_flow: MassFlow, core: TwoShaftCore) -> bool:
    return mass_flow == core.mass_flow


@equation
def preheat_output(preheated_temperature: AbsoluteTemperature, recuperator: Recuperator) -> bool:
    return preheated_temperature == recuperator.cold_out


@equation
def cold_supply(core: TwoShaftCore, recuperator: Recuperator) -> bool:

    return recuperator.cold_in == core.high_pressure_compressor_exit_temperature


@equation
def hot_supply(core: TwoShaftCore, recuperator: Recuperator) -> bool:

    return recuperator.hot_in == core.exit_temperature


@equation
def effectiveness_supply(effectiveness: Ratio, recuperator: Recuperator) -> bool:

    return recuperator.effectiveness == effectiveness


@equation
def combustion(heat_input: SpecificWork, core: TwoShaftCore, recuperator: Recuperator) -> bool:

    return heat_input == core.specific_heat * (core.turbine_inlet_temperature - recuperator.cold_out)


@equation
def power_supply(shaft_power: Power, core: TwoShaftCore) -> bool:

    return shaft_power == core.shaft_power


@equation
def inlet_output(turbine_inlet_temperature: AbsoluteTemperature, core: TwoShaftCore) -> bool:

    return turbine_inlet_temperature == core.turbine_inlet_temperature


@equation
def exit_output(exit_temperature: AbsoluteTemperature, core: TwoShaftCore) -> bool:

    return exit_temperature == core.exit_temperature


recuperated_model = Implementation(
    RecuperatedCore,
    [
        core_inlet_temperature,
        core_low_pressure_compressor_pressure_ratio,
        core_high_pressure_compressor_pressure_ratio,
        core_low_pressure_compressor_efficiency,
        core_high_pressure_compressor_efficiency,
        core_low_pressure_shaft_efficiency,
        core_high_pressure_shaft_efficiency,
        core_gamma,
        core_specific_heat,
        core_mass_flow,
        preheat_output,
        cold_supply,
        hot_supply,
        effectiveness_supply,
        combustion,
        power_supply,
        inlet_output,
        exit_output,
    ],
    internal_implementations={"core": model_module.core_model, "recuperator": Implementation(Recuperator, [recovery])},
)

inputs = {
    "inlet_temperature": (288 * absolute_kelvin),
    "low_pressure_compressor_pressure_ratio": (2 * UNITLESS),
    "high_pressure_compressor_pressure_ratio": (6 * UNITLESS),
    "low_pressure_compressor_efficiency": (0.88 * UNITLESS),
    "high_pressure_compressor_efficiency": (0.86 * UNITLESS),
    "low_pressure_shaft_efficiency": (0.99 * UNITLESS),
    "high_pressure_shaft_efficiency": (0.99 * UNITLESS),
    "gamma": (1.4 * UNITLESS),
    "specific_heat": 1.005 * kilojoule / (kilogram * kelvin),
    "mass_flow": 20.0 * kilogram / second,
    "heat_input": 600.0 * kilojoule / kilogram,
    "effectiveness": (0.6 * UNITLESS),
    "shaft_power": 2.0 * megawatt,
}

with recuperated_model:
    recuperated = RecuperatedCore(**inputs)
    recuperated_results = {
        "turbine_inlet_temperature": recuperated.turbine_inlet_temperature,
        "exit_temperature": recuperated.exit_temperature,
        "preheated_temperature": recuperated.preheated_temperature,
    }

for name, value in recuperated_results.items():
    print(f"{name}: {value.convert_to(absolute_kelvin).value:.1f} K")
```

The calculated temperatures are approximately:

| Value | Temperature |
| --- | ---: |
| Turbine inlet | 1448.8 K |
| Turbine exit, before recovery | 993.5 K |
| Preheated air entering the combustor | 851.8 K |

Neither turbine temperature was supplied. The core and recuperator constraints determine them together.

### Check the result independently

The supplied compressor assumptions determine the compressor temperature rises first.

Let `drop` be the total turbine temperature drop required by the two shaft balances. The remaining equations can then be reduced by hand to:

\[
T_{turbine}=T_{compressor}+\frac{q_{in}/c_p-\varepsilon\,drop}{1-\varepsilon}
\]

and:

\[
T_{exhaust}=T_{turbine}-drop
\]

We can use that as a numerical check without calling a linear solver:

```python exec="on" source="above" session="recuperation"
cp = 1005.0  # J/(kg K)

exponent = (1.4 - 1.0) / 1.4

lp_rise = 288.0 * (2.0**exponent - 1.0) / 0.88

hp_inlet = 288.0 + lp_rise

hp_rise = hp_inlet * (6.0**exponent - 1.0) / 0.86

compressor_exit = hp_inlet + hp_rise

drop = hp_rise / 0.99 + lp_rise / 0.99 + 2_000_000.0 / (20.0 * cp * 0.99)

expected_inlet = compressor_exit + (600_000.0 / cp - 0.6 * drop) / (1.0 - 0.6)

expected_exit = expected_inlet - drop

expected_preheat = compressor_exit + 0.6 * (expected_exit - compressor_exit)

np.testing.assert_allclose(
    [
        recuperated_results[name].convert_to(absolute_kelvin).value
        for name in ("turbine_inlet_temperature", "exit_temperature", "preheated_temperature")
    ],
    [expected_inlet, expected_exit, expected_preheat],
    rtol=2e-5,
    atol=2e-3,
)

# The supplied heat and turbine work balances must close.

assert np.isclose(cp * (expected_inlet - expected_preheat), 600_000.0)

assert compressor_exit < expected_preheat < expected_exit < expected_inlet

hot_side_exit = expected_exit - (expected_preheat - compressor_exit)

assert hot_side_exit > compressor_exit
```

This check also confirms that the exhaust is hot enough to preheat the compressed air for this operating point. A numerical solution outside those temperature relationships would need a different physical interpretation or a revised model.

At effectiveness one, this simplified feedback problem loses its temperature anchor: the reduced equation's denominator vanishes. The model therefore needs a sensible effectiveness and boundary assumptions as well as a structurally valid plan. The linear solver is not a substitute for checking them.

The useful change is in how the model can be used. The original core still supports decomposable forward and inverse questions. The recuperated assembly adds a request whose valid computation contains a simultaneous linear block spanning its children.

[Systems of systems](../guide/systems-of-systems.md) · [Coupled systems](../guide/coupled-systems.md) · [Worked examples](../index.md#worked-examples)
