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

    from bilt.units import meter, newton

    root = (mo.notebook_dir() or Path("packages/examples/notebooks").resolve()).parents[2]
    load_model = run_path(str(root / "scripts/docs_examples.py"))["load_model"]
    model = load_model(root / "docs/worked_examples/two-springs-in-series.md")
    return meter, mo, model, newton, np, plt


@app.cell
def _(mo):
    mo.md(
        """
        # Two springs in series

        Change the stiffnesses and choose which quantity to prescribe.
        Bilt evaluates the same equations in different directions.
        All quantities are expressed in SI units.
        """
    )
    return


@app.cell
def _(mo):
    first = mo.ui.slider(50, 500, step=25, value=100, label="Spring 1 (N/m)")
    second = mo.ui.slider(50, 500, step=25, value=300, label="Spring 2 (N/m)")
    mode = mo.ui.dropdown(
        ["Total extension", "Force", "First extension"], value="Total extension", label="Known quantity"
    )
    extension = mo.ui.slider(0.025, 0.5, step=0.025, value=0.1, label="Known extension (m)")
    applied_force = mo.ui.slider(1, 50, step=0.5, value=7.5, label="Known force (N)")
    mo.vstack([first, second, mode, extension, applied_force])
    return applied_force, extension, first, mode, second


@app.cell
def _(applied_force, extension, first, meter, mode, model, newton, np, second):
    k1, k2 = first.value, second.value
    stiffnesses = {
        "first_stiffness": k1 * newton / meter,
        "second_stiffness": k2 * newton / meter,
    }
    if mode.value == "Force":
        known = {"force": applied_force.value * newton}
        expected_force = applied_force.value
    elif mode.value == "First extension":
        known = {"first_extension": extension.value * meter}
        expected_force = k1 * extension.value
    else:
        known = {"total_extension": extension.value * meter}
        expected_force = extension.value / (1 / k1 + 1 / k2)

    with model.double_spring:
        spring = model.DoubleSpring(**stiffnesses, **known)
        force = float(spring.force.convert_to(newton).value)
        x1 = float(spring.first_extension.convert_to(meter).value)
        x2 = float(spring.second_extension.convert_to(meter).value)
        total = float(spring.total_extension.convert_to(meter).value)

    np.testing.assert_allclose(
        [force, x1, x2, total],
        [expected_force, expected_force / k1, expected_force / k2, expected_force / k1 + expected_force / k2],
        rtol=2e-5,
    )
    return force, k1, k2, total, x1, x2


@app.cell
def _(force, mo, total, x1, x2):
    mo.md(
        f"""
        **Bilt result:** {force:.3f} N; individual extensions {x1:.4f} m
        and {x2:.4f} m; total extension {total:.4f} m.

        The result agrees with the independent series-spring formula.
        """
    )
    return


@app.cell
def _(force, k1, k2, np, plt, total, x1, x2):
    _fig, _ax = plt.subplots()
    _x = np.linspace(0, total * 1.1, 100)
    _ax.plot(_x, k1 * _x, label="Spring 1")
    _ax.plot(_x, k2 * _x, label="Spring 2")
    _ax.scatter([x1, x2], [force, force], label="Operating point")
    _ax.set(xlabel="Extension (m)", ylabel="Force (N)")
    _ax.legend()
    plt.close(_fig)
    _fig
    return


if __name__ == "__main__":
    app.run()
