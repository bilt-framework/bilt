# Battery-electric mission model with quasi-Monte Carlo broadcasting

Evaluate one scalar engineering model over **196,608 mission cases**:
eight independently scrambled Sobol designs, 1,024 points per design, six
routes and four payloads. Bilt aligns the named axes and broadcasts the
calculation; no loop over mission evaluations is needed.

| Axis | Meaning | Size |
| --- | --- | ---: |
| `scramble` | Independent Sobol randomizations | 8 |
| `sample` | Points within each design | 1024 |
| `route` | Mission distance | 6 |
| `payload_case` | Payload alternative | 4 |

The aircraft and uncertainty distributions are illustrative, not validated
performance or uncertainty models. Sobol points within a design are not
independent random samples.

<!-- markdown-exec: hidden setup -->

```python exec="on" session="qmc"
from dataclasses import dataclass

import matplotlib

# markdown-exec runs Python in a worker thread. Use a non-interactive backend.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta, lognorm, norm, qmc

from bilt import Axis, Quantity, tensor
from bilt.units import UNITLESS, kilogram, kilometer, kilowatthour, tonne


from runpy import run_path

helpers = run_path("scripts/docs_examples.py")
load_model = helpers["load_model"]
render_plot = helpers["render_plot"]
```

## 1. Define the engineering model

Payload and empty mass determine mission energy, required battery mass and
margin against a battery-mass limit. The transforms use dimensional aliases
and scalar relationships, with no sampling or broadcasting code.

<!-- model-source: start -->

```python exec="off"
from typing import Annotated

from bilt import Implementation, Interface, Quantity, field, system, transform
from bilt.units.dimensions import DIMENSIONLESS, ENERGY, LENGTH, MASS


Mass = Annotated[Quantity, MASS]
Length = Annotated[Quantity, LENGTH]
Energy = Annotated[Quantity, ENERGY]
SpecificEnergy = Annotated[Quantity, ENERGY / MASS]
EnergyIntensity = Annotated[Quantity, ENERGY / (LENGTH * MASS)]
Ratio = Annotated[Quantity, DIMENSIONLESS]


@system
class Mission(metaclass=Interface):
    specific_energy: SpecificEnergy = field()
    propulsive_efficiency: Ratio = field()
    energy_multiplier: Ratio = field()

    distance: Length = field()
    payload: Mass = field()

    empty_mass: Mass = field()
    energy_intensity: EnergyIntensity = field()
    usable_fraction: Ratio = field()
    max_battery_mass: Mass = field()

    gross_mass: Mass = field()
    shaft_energy: Energy = field()
    electrical_energy: Energy = field()
    battery_mass: Mass = field()
    battery_margin: Mass = field()


@transform
def gross_mass(payload: Mass, empty_mass: Mass) -> Mass:
    return empty_mass + payload


@transform
def shaft_energy(
    energy_multiplier: Ratio,
    distance: Length,
    gross_mass: Mass,
    energy_intensity: EnergyIntensity,
) -> Energy:
    return energy_multiplier * distance * gross_mass * energy_intensity


@transform
def electrical_energy(
    shaft_energy: Energy,
    propulsive_efficiency: Ratio,
) -> Energy:
    return shaft_energy / propulsive_efficiency


@transform
def battery_mass(
    electrical_energy: Energy,
    specific_energy: SpecificEnergy,
    usable_fraction: Ratio,
) -> Mass:
    return electrical_energy / (specific_energy * usable_fraction)


@transform
def battery_margin(
    battery_mass: Mass,
    max_battery_mass: Mass,
) -> Mass:
    return max_battery_mass - battery_mass


mission_model = Implementation(
    Mission,
    [gross_mass, shaft_energy, electrical_energy, battery_mass, battery_margin],
)
```

<!-- model-source: end -->

<!-- markdown-exec: hidden setup -->

```python exec="on" session="qmc"
model_module = load_model(
    "docs/worked_examples/battery-electric-mission-model-with-quasi-monte-carlo-broadcasting.md",
)

Mission = model_module.Mission
mission_model = model_module.mission_model
```

## 2. Generate uncertain inputs

Create eight independent scrambled Sobol designs and map their three
coordinates through inverse CDFs for battery specific energy, propulsive
efficiency and mission energy multiplier. Each resulting array has shape
`(8, 1024)`.

```python exec="on" source="above" session="qmc"
@dataclass(frozen=True)
class QMCInputs:
    specific_energy_kwh_per_t: np.ndarray
    propulsive_efficiency: np.ndarray
    energy_multiplier: np.ndarray


def scrambled_sobol_inputs(
    *,
    scrambles: int = 8,
    power: int = 10,
    seed: int = 1_000,
) -> QMCInputs:
    samples = 2**power
    uniforms = np.empty((scrambles, samples, 3), dtype=float)

    # The loop creates independent randomized QMC replicates.
    # It is not a loop over model evaluations.
    for scramble_index in range(scrambles):
        engine = qmc.Sobol(
            d=3,
            scramble=True,
            seed=seed + scramble_index,
        )
        uniforms[scramble_index] = engine.random_base2(power)

    eps = np.finfo(float).eps
    uniforms = np.clip(uniforms, eps, 1.0 - eps)

    return QMCInputs(
        specific_energy_kwh_per_t=norm.ppf(uniforms[..., 0], loc=450.0, scale=45.0),
        propulsive_efficiency=0.70 + 0.25 * beta.ppf(uniforms[..., 1], a=12.0, b=3.0),
        energy_multiplier=lognorm.ppf(uniforms[..., 2], s=0.08, scale=1.0),
    )


draws = scrambled_sobol_inputs(scrambles=8, power=10)
print(draws.specific_energy_kwh_per_t.shape)
```

```python exec="on" html="on" source="above" session="qmc"
fig, axes = plt.subplots(1, 3, figsize=(12, 3), constrained_layout=True)
for ax, values, label in zip(
    axes,
    (draws.specific_energy_kwh_per_t, draws.propulsive_efficiency, draws.energy_multiplier),
    ("Battery specific energy (kWh/t)", "Propulsive efficiency", "Mission energy multiplier"),
    strict=True,
):
    ax.hist(values.ravel(), bins=40)
    ax.set_xlabel(label)
    ax.set_ylabel("Count")
print(render_plot())
```

## 3. Give the values named domains

The uncertainty arrays share `(scramble, sample)`. Distance and payload
have their own axes. Scalar aircraft assumptions broadcast over all four.

```python exec="on" source="above" session="qmc"
scramble = Axis("scramble")
sample = Axis("sample")
route = Axis("route")
payload_case = Axis("payload_case")

distances_km = np.array([150.0, 250.0, 350.0, 450.0, 550.0, 650.0])
payloads_t = np.array([2.0, 4.0, 6.0, 8.0])

mission = Mission(
    specific_energy=tensor(draws.specific_energy_kwh_per_t, over=(scramble, sample), unit=kilowatthour / tonne),
    propulsive_efficiency=tensor(draws.propulsive_efficiency, over=(scramble, sample), unit=UNITLESS),
    energy_multiplier=tensor(draws.energy_multiplier, over=(scramble, sample), unit=UNITLESS),
    distance=tensor(distances_km, over=route, unit=kilometer),
    payload=tensor(payloads_t, over=payload_case, unit=tonne),
    empty_mass=20.0 * tonne,
    energy_intensity=0.18 * kilowatthour / (kilometer * tonne),
    usable_fraction=(0.85 * UNITLESS),
    max_battery_mass=7.5 * tonne,
)
```

## 4. Evaluate the complete domain product

Bilt combines the participating domains into
`(scramble, sample, route, payload_case)`. The mass results are in coherent
SI units, so convert explicitly before using tonnes for plots.

```python exec="on" source="above" session="qmc"
with mission_model:
    battery_mass = mission.battery_mass
    battery_margin = mission.battery_margin

print(battery_mass.domain)
print(battery_mass.values.shape)

# Calculated masses are returned in the coherent SI unit: kilograms.
assert battery_mass.unit == kilogram
assert battery_margin.unit == kilogram
battery_mass_in_tonnes = battery_mass.convert_to(tonne)

assert battery_mass.values.shape == (8, 1024, 6, 4)
assert battery_margin.values.shape == (8, 1024, 6, 4)
feasible = battery_margin.convert_to(tonne).values >= 0.0
```

A non-negative margin means feasible. The comparison and statistical
reductions below use NumPy arrays outside the Bilt model; concrete tensors
do not currently support general eager named reductions.

## 5. Estimate feasibility

For the 450 km route and 6 t payload, inspect the mass distribution:

```python exec="on" html="on" source="above" session="qmc"
route_index = 3
payload_index = 2

selected_battery_mass = battery_mass_in_tonnes.values[
    :,
    :,
    route_index,
    payload_index,
].ravel()

plt.hist(selected_battery_mass, bins=40)
plt.axvline(
    mission.max_battery_mass.convert_to(tonne).value,
    linestyle="--",
    label="Maximum battery mass",
)
plt.xlabel("Required battery mass (t)")
plt.ylabel("Count")
plt.title("450 km route, 6 t payload")
plt.legend()
print(render_plot())
```

First reduce over samples within each scramble, then estimate uncertainty
from the variation across independent scrambles. The remaining axes are
`(route, payload_case)`.

```python exec="on" source="above" session="qmc"
probability_by_scramble = feasible.mean(axis=1)

probability = probability_by_scramble.mean(axis=0)
standard_error = probability_by_scramble.std(axis=0, ddof=1) / np.sqrt(probability_by_scramble.shape[0])

print(probability.shape)
print(
    probability[route_index, payload_index],
    standard_error[route_index, payload_index],
)
```

```python exec="on" html="on" source="above" session="qmc"
fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
for payload_index, payload_t in enumerate(payloads_t):
    axes[0].plot(distances_km, probability[:, payload_index], marker="o", label=f"{payload_t:g} t")
    axes[1].plot(distances_km, standard_error[:, payload_index], marker="o", label=f"{payload_t:g} t")

axes[0].set(xlabel="Route distance (km)", ylabel="Probability of feasibility", ylim=(0.0, 1.0))
axes[1].set(xlabel="Route distance (km)", ylabel="Estimated RQMC standard error")
for ax in axes:
    ax.legend(title="Payload")
print(render_plot())
```

```python exec="on" html="on" source="above" session="qmc"
image = plt.imshow(
    probability.T,
    aspect="auto",
    origin="lower",
    extent=[
        distances_km[0],
        distances_km[-1],
        payloads_t[0],
        payloads_t[-1],
    ],
    vmin=0.0,
    vmax=1.0,
)
plt.colorbar(image, label="Estimated probability of feasibility")
plt.xlabel("Route distance (km)")
plt.ylabel("Payload (t)")
plt.title("Battery-feasibility probability")
print(render_plot())
```

## 6. Check sampling stability

Use nested prefixes of the same Sobol designs to see whether the selected
450 km / 6 t estimate stabilises as the sample count increases.

```python exec="on" source="above" session="qmc"
route_index = 3
payload_index = 2

powers = np.arange(5, 11)
sample_counts = 2**powers

convergence_probability = []
convergence_standard_error = []

for sample_count in sample_counts:
    estimates = feasible[
        :,
        :sample_count,
        route_index,
        payload_index,
    ].mean(axis=1)

    convergence_probability.append(estimates.mean())
    convergence_standard_error.append(estimates.std(ddof=1) / np.sqrt(estimates.size))
```

```python exec="on" html="on" source="above" session="qmc"
fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
estimates = np.asarray(convergence_probability)
errors = 2 * np.asarray(convergence_standard_error)

ax.errorbar(
    sample_counts,
    estimates,
    yerr=errors,
    marker="o",
    capsize=4,
    label="Estimate ± 2 standard errors",
)
ax.set_xscale("log", base=2)
ax.set_xticks(sample_counts, labels=[str(count) for count in sample_counts])
ax.set(
    xlabel="Sobol samples per scramble",
    ylabel="Estimated feasibility probability",
    title="Sampling stability: 450 km route, 6 t payload",
)
# Keep the full error bars visible while focusing on the observed variation.
lower = (estimates - errors).min()
upper = (estimates + errors).max()
padding = max(0.002, 0.1 * (upper - lower))
ax.set_ylim(lower - padding, upper + padding)
ax.yaxis.set_major_formatter("{x:.1%}")
ax.grid(axis="y", alpha=0.3)
ax.legend()
print(render_plot())
```

The probability settles near 0.93. The vertical axis is zoomed to show the
variation in the estimates and their error bars, rather than spanning 0 to 1.
Error bars show approximately ±2
estimated standard errors across the eight independent scrambles, not
variation between individual Sobol points. This is a sampling-stability
check, not a convergence-rate claim or a runtime benchmark; the feasibility
indicator is discontinuous.

## Try it yourself

Change the route grid, payload cases, sampling power or battery-mass limit.
The engineering transforms need no changes. Bilt handles named-axis
broadcasting, while NumPy and SciPy handle sampling and statistical analysis.

[Axes, domains and tensors](../guide/dimensions-domains-and-tensors.md) · [Tensor reductions](../api/tensors.md#reductions) · [Worked examples](../index.md#worked-examples)
