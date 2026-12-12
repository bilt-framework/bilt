# Interactive engineering notebook pilot

These marimo notebooks use the same equations and preview implementations as
the existing Bilt worked examples. They are optional experiments, not a
replacement for Zensical documentation or a supported public API.

| Notebook | Explore | Canonical model |
| --- | --- | --- |
| [Two springs](two_springs.py) | Forward, inverse and coupled evaluation | [Worked example](../../../docs/worked_examples/two-springs-in-series.md) |
| [Battery mission](battery_mission.py) | Named-axis broadcasting and randomized QMC sampling | [Worked example](../../../docs/worked_examples/battery-electric-mission-model-with-quasi-monte-carlo-broadcasting.md) |
| [Elastic rod](elastic_rod.py) | Experimental symbolic verification and spatial solving | [Worked example](../../../docs/preview-features/verified-elastic-rod.md) |

## Run locally

From the repository root, with Python 3.15 and the usual Rust toolchain:

```sh
uv sync --locked --group docs
uv run --locked --group docs --with marimo==0.26.1 marimo edit packages/examples/notebooks
```

Or open an individual notebook as a read-only interactive application:

```sh
uv run --locked --group docs --with marimo==0.26.1 marimo run packages/examples/notebooks/two_springs.py
```

The temporary uv dependency overlay deliberately avoids modifying Bilt's
project dependencies or lockfile. The marimo version is pinned for the
pilot, but its transitive overlay dependencies are not locked. A permanent
integration would need a separately locked environment.

The spring and mission notebooks use the existing documentation source
loader, which preserves source inspection for Bilt's decorators. The rod
uses the existing examples package. The mission notebook reproduces the
documented sampling assumptions but does not duplicate its engineering
equations. The rod and its scalar verification are experimental.

## Validate and compare

```sh
for notebook in two_springs battery_mission elastic_rod; do
    uv run --locked --group docs --with marimo==0.26.1 python "packages/examples/notebooks/$notebook.py" || exit 1
    uv run --locked --group docs --with marimo==0.26.1 marimo export html "packages/examples/notebooks/$notebook.py" -o "/tmp/$notebook.html" || exit 1
done
```

Each notebook includes independent numerical or property assertions. The
optional pilot workflow runs the default notebook states and exports static
HTML snapshots. Static HTML is not interactive; interactive use requires
a local Python runtime. Browser-only WebAssembly is out of scope.

For the pilot, assess the default and altered inputs in the editor, reactive
updates, plotting, readability of Git diffs and whether HTML export could
reduce the maintenance cost of executable worked examples. Compare with
the existing pages before adopting a new documentation pipeline.
