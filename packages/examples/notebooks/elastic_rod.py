import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from examples.elastic_rod import elastic_rod, fixed_end_rod
    from examples.elastic_rod_verification import (
        element_model,
        end_force_model,
        negative_energy_model,
        reversed_force_model,
        verify_element,
        verify_end_forces,
    )

    from bilt import PYTHON_BACKEND

    return (
        PYTHON_BACKEND,
        elastic_rod,
        element_model,
        end_force_model,
        fixed_end_rod,
        mo,
        negative_energy_model,
        np,
        plt,
        reversed_force_model,
        verify_element,
        verify_end_forces,
    )


@app.cell
def _(mo):
    mo.md(
        """
        # Energy-based elastic rod (experimental preview)

        A fixed-end unit rod with axial rigidity 1 N and uniform loading
        1 N/m. The local force law is derived from strain energy.
        Explore the scalar verification reports and the spatial solution
        separately. Local certificates do not prove full-grid correctness.
        """
    )
    return


@app.cell
def _(mo):
    law = mo.ui.dropdown(
        ["Correct", "Reversed force", "Negative energy"], value="Correct", label="Scalar constitutive law"
    )
    elements = mo.ui.dropdown(["4", "16", "64"], value="16", label="Number of elements")
    mo.hstack([law, elements])
    return elements, law


@app.cell
def _(element_model, law, mo, negative_energy_model, reversed_force_model, verify_element):
    _models = {
        "Correct": element_model,
        "Reversed force": reversed_force_model,
        "Negative energy": negative_energy_model,
    }
    report = verify_element(_models[law.value]())
    assert report.all_proven == (law.value == "Correct")
    _rows = [{"Property": type(_result.property).__name__, "Status": _result.status} for _result in report.results]
    mo.vstack(
        [
            mo.md("## Local constitutive verification (assuming nonnegative stiffness)"),
            mo.ui.table(_rows, selection=None),
            mo.md("**different** is an exact mismatch; **unknown** means not proven."),
        ]
    )
    return


@app.cell
def _(end_force_model, mo, verify_end_forces):
    good = verify_end_forces(end_force_model())
    bad = verify_end_forces(end_force_model(wrong_sign=True))
    assert good.all_proven
    assert not bad.all_proven
    mo.md(
        f"""
        ## Scalar end-force balance

        Correct contributions: **{good.results[0].status}**.
        Wrong sign: **{bad.results[0].status}**.

        This checks a separate two-end scalar model, not tensor topology.
        """
    )
    return


@app.cell
def _(PYTHON_BACKEND, elastic_rod, elements, fixed_end_rod, np):
    count = int(elements.value)
    x = np.linspace(0, 1, count + 1)
    with PYTHON_BACKEND, elastic_rod():
        rod = fixed_end_rod(count)
        displacement = rod.displacement.values
        load = rod.load.values
    exact = x * (1 - x) / 2
    reactions = load[[0, -1]] - 0.5 / count
    np.testing.assert_allclose(displacement, exact, atol=1e-6)
    np.testing.assert_allclose(reactions, [-0.5, -0.5], atol=1e-6)
    np.testing.assert_allclose(load.sum(), 0.0, atol=1e-5)
    return count, displacement, reactions, x


@app.cell
def _(count, displacement, mo, reactions):
    mo.md(
        f"""
        ## Spatial solution using the correct law

        The spatial solve is always run using the unmodified rod model,
        regardless of the scalar law selected above.

        **{count} elements:** maximum displacement {displacement.max():.6f} m;
        support reactions {reactions[0]:.6f} N and {reactions[1]:.6f} N.
        Both agree with the analytical solution.
        """
    )
    return


@app.cell
def _(displacement, np, plt, x):
    _fig, _ax = plt.subplots()
    _dense = np.linspace(0, 1, 200)
    _ax.plot(_dense, _dense * (1 - _dense) / 2, label="Analytical")
    _ax.scatter(x, displacement, label="Bilt")
    _ax.set(xlabel="Position (m)", ylabel="Displacement (m)")
    _ax.legend()
    plt.close(_fig)
    _fig
    return


if __name__ == "__main__":
    app.run()
