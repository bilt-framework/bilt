# Bilt engineering examples workspace

This workspace package is a place for small, testable engineering components
and exploratory examples developed alongside Bilt. It is not part of the
supported public Bilt API or a separately published collection of validated
engineering models.

## Existing example code

| Component | Source | Tests |
| --- | --- | --- |
| Heat-exchanger tube geometry | [`src/examples/hx/geometry/_tube_geometry.py`](src/examples/hx/geometry/_tube_geometry.py) | [`tests/test_geometry.py`](tests/test_geometry.py) |

The geometry helpers currently implement plain Python calculations for tube
inner radius and diameter, flow area, element length and outer surface area.
They are a starting point for reusable engineering components, not yet a
complete equation-oriented heat-exchanger model.

## Run the examples

Work from the root of the Bilt repository, using its Python 3.15 environment.
A source checkout builds Bilt's native extension, so install a Rust toolchain
as described in the [root README](../../README.md). The root development
dependency group includes this workspace package.

```sh
uv sync --locked
uv run pytest packages/examples/tests
```

To execute the documentation examples and build their plots and diagrams:

```sh
uv sync --locked --all-extras --all-groups
uv run pytest tests/docs
uv run zensical build --clean --strict
```

These commands run the models from their displayed Python source using the
repository's locked dependencies. For trying a model against a released
wheel instead, follow the installation instructions in the corresponding
documentation channel.

## Learn Bilt by capability

The runnable model tutorials live in the documentation, not in this package:

| Capability | Tutorial or application |
| --- | --- |
| Forward and inverse evaluation | [First model](../../docs/getting-started/first-model.md) |
| Physical dimensions and conversion | [Units](../../docs/guide/units.md) |
| Coupled linear equations and subsystem composition | [Two springs in series](../../docs/worked_examples/two-springs-in-series.md) |
| Hierarchical thermodynamic systems | [Two-shaft gas turbine](../../docs/worked_examples/two-shaft-gas-turbine.md) |
| Coupled thermal feedback | [Recuperated gas turbine](../../docs/worked_examples/recuperated-gas-turbine.md) |
| Named-axis broadcasting and uncertainty propagation | [Battery-electric mission](../../docs/worked_examples/battery-electric-mission-model-with-quasi-monte-carlo-broadcasting.md) |
| Backend compilation and performance | [JAX worked example](../../docs/worked_examples/compiling-a-bilt-model-with-JAX.md) |

When adding a workspace example, use the documented public modelling API and
include numerical checks against known results. Distinguish a prototype from a
supported capability and keep framework-internal experiments out of user examples.
