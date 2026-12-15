import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path
    from runpy import run_path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.stats import beta, lognorm, norm, qmc

    from bilt import Axis, tensor
    from bilt.units import UNITLESS, kilometer, kilowatthour, tonne

    root = (mo.notebook_dir() or Path("packages/examples/notebooks").resolve()).parents[2]
    load_model = run_path(str(root / "scripts/docs_examples.py"))["load_model"]
    model = load_model(
        root / "docs/worked_examples/battery-electric-mission-model-with-quasi-monte-carlo-broadcasting.md"
    )
    return Axis, UNITLESS, beta, kilometer, kilowatthour, lognorm, mo, model, norm, np, plt, qmc, tensor, tonne


@app.cell
def _(mo):
    mo.md(
        """
        # Battery-electric mission uncertainty

        Evaluate the documented illustrative aircraft model over independent
        named axes. Eight independently scrambled Sobol designs quantify
        numerical sampling uncertainty. These assumptions are not validated
        aircraft performance or uncertainty models.
        """
    )
    return


@app.cell
def _(mo):
    power = mo.ui.slider(5, 10, value=10, label="Sobol power (samples = 2**power)")
    mass_limit = mo.ui.slider(4.0, 12.0, step=0.5, value=7.5, label="Maximum battery mass (t)")
    mo.hstack([power, mass_limit])
    return mass_limit, power


@app.cell
def _(beta, lognorm, norm, np, power, qmc):
    uniforms = np.stack([qmc.Sobol(d=3, scramble=True, seed=1000 + i).random_base2(power.value) for i in range(8)])
    eps = np.finfo(float).eps
    uniforms = np.clip(uniforms, eps, 1 - eps)
    specific_energy = norm.ppf(uniforms[..., 0], loc=450.0, scale=45.0)
    efficiency = 0.70 + 0.25 * beta.ppf(uniforms[..., 1], a=12.0, b=3.0)
    multiplier = lognorm.ppf(uniforms[..., 2], s=0.08, scale=1.0)
    return efficiency, multiplier, specific_energy


@app.cell
def _(np):
    distances = np.array([150.0, 250.0, 350.0, 450.0, 550.0, 650.0])
    payloads = np.array([2.0, 4.0, 6.0, 8.0])
    return distances, payloads


@app.cell
def _(mo):
    route_choice = mo.ui.dropdown(["150", "250", "350", "450", "550", "650"], value="450", label="Route (km)")
    payload_choice = mo.ui.dropdown(["2", "4", "6", "8"], value="6", label="Payload (t)")
    mo.hstack([route_choice, payload_choice])
    return payload_choice, route_choice


@app.cell
def _(
    Axis,
    UNITLESS,
    distances,
    efficiency,
    kilometer,
    kilowatthour,
    mass_limit,
    model,
    multiplier,
    np,
    payloads,
    specific_energy,
    tensor,
    tonne,
):
    _scramble, _sample, _route, _payload = (Axis(name) for name in ("scramble", "sample", "route", "payload_case"))
    mission = model.Mission(
        specific_energy=tensor(specific_energy, over=(_scramble, _sample), unit=kilowatthour / tonne),
        propulsive_efficiency=tensor(efficiency, over=(_scramble, _sample), unit=UNITLESS),
        energy_multiplier=tensor(multiplier, over=(_scramble, _sample), unit=UNITLESS),
        distance=tensor(distances, over=_route, unit=kilometer),
        payload=tensor(payloads, over=_payload, unit=tonne),
        empty_mass=20.0 * tonne,
        energy_intensity=0.18 * kilowatthour / (kilometer * tonne),
        usable_fraction=0.85 * UNITLESS,
        max_battery_mass=mass_limit.value * tonne,
    )
    with model.mission_model:
        battery_mass = mission.battery_mass.convert_to(tonne).values
        battery_margin = mission.battery_margin.convert_to(tonne).values

    _expected = (
        (multiplier / (efficiency * specific_energy * 0.85))[..., None, None]
        * distances[None, None, :, None]
        * (20.0 + payloads[None, None, None, :])
        * 0.18
    )
    np.testing.assert_allclose(battery_mass, _expected, rtol=2e-5)
    np.testing.assert_allclose(battery_margin, mass_limit.value - _expected, rtol=2e-5, atol=1e-5)
    feasible = battery_margin >= 0.0
    by_scramble = feasible.mean(axis=1)
    probability = by_scramble.mean(axis=0)
    standard_error = by_scramble.std(axis=0, ddof=1) / np.sqrt(by_scramble.shape[0])
    return battery_mass, feasible, probability, standard_error


@app.cell
def _(distances, np, payload_choice, payloads, route_choice):
    route_index = int(np.flatnonzero(distances == float(route_choice.value))[0])
    payload_index = int(np.flatnonzero(payloads == float(payload_choice.value))[0])
    return payload_index, route_index


@app.cell
def _(battery_mass, mo, payload_index, probability, route_index, standard_error):
    mo.md(
        f"""
        **{battery_mass.size:,} Bilt mission evaluations.**

        Selected scenario feasibility: {probability[route_index, payload_index]:.1%}.

        Estimated standard error across independent scrambles:
        {standard_error[route_index, payload_index]:.2%}.
        """
    )
    return


@app.cell
def _(distances, payloads, plt, probability):
    _fig, _ax = plt.subplots()
    for _index, _payload_t in enumerate(payloads):
        _ax.plot(distances, probability[:, _index], marker="o", label=f"{_payload_t:g} t")
    _ax.set(xlabel="Route (km)", ylabel="Estimated feasibility", ylim=(0, 1))
    _ax.legend(title="Payload")
    plt.close(_fig)
    _fig
    return


@app.cell
def _(battery_mass, mass_limit, payload_index, plt, route_index):
    _fig, _ax = plt.subplots()
    _ax.hist(battery_mass[:, :, route_index, payload_index].ravel(), bins=40)
    _ax.axvline(mass_limit.value, linestyle="--", label="Battery mass limit")
    _ax.set(xlabel="Required battery mass (t)", ylabel="Count")
    _ax.legend()
    plt.close(_fig)
    _fig
    return


@app.cell
def _(feasible, np, payload_index, plt, power, route_index):
    _counts = 2 ** np.arange(5, power.value + 1)
    _replicates = np.stack([feasible[:, :_count, route_index, payload_index].mean(axis=1) for _count in _counts])
    _means = _replicates.mean(axis=1)
    _errors = 2 * _replicates.std(axis=1, ddof=1) / np.sqrt(_replicates.shape[1])
    _fig, _ax = plt.subplots()
    _ax.errorbar(_counts, _means, yerr=_errors, marker="o", capsize=4)
    _ax.set_xscale("log", base=2)
    _ax.set_xticks(_counts, labels=[str(_count) for _count in _counts])
    _ax.set(xlabel="Samples per scramble", ylabel="Feasibility (±2 estimated standard errors)")
    plt.close(_fig)
    _fig
    return


if __name__ == "__main__":
    app.run()
