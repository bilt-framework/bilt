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

## Preview example: energy-derived elastic rod

[`elastic_rod.py`](src/examples/elastic_rod.py) combines partial boundary
conditions, relative coordinate stencils, grouped summation, and a local
constitutive law derived by `grad`. The same implementation is used on
multiple resolutions. This is an experimental example, not a stable API.

```python
from examples.elastic_rod import elastic_rod, fixed_end_rod

with elastic_rod():
    rod = fixed_end_rod(16)
    print(rod.displacement.values)
    print(rod.load.values)
```

The reference rod has length 1 m, axial rigidity 1 N and uniform axial
loading 1 N/m. For element spacing h, the element stiffness is 1 N / h.
Interior nodes prescribe the distributed load times h and the endpoints
prescribe zero displacement. The missing endpoint loads are solved as net
nodal forces; subtract the half-element applied load at each endpoint to
obtain the physical support reactions. The analytical displacement in
metres is x(1-x)/2 for x in [0,1] measured in metres. Both support
reactions are -0.5 N. Tests compare displacement, extension, force,
reaction and global balance on 4, 16 and 64 elements with Python and JAX.

The force law uses the actual local symbolic derivative of the quadratic
strain energy; it does not require a tensor derivative or an extra nonlinear
energy equation. No explicit incidence matrix is written in the model.
The bounded dense solver is intended for demonstration, not large meshes.

The [preview worked example](../../docs/preview-features/verified-elastic-rod.md)
adds pre-solve scalar property and conservation certificates, including
incorrect sign variants. These are not full-grid tensor proofs.

Run this specific example's validation with:

```sh
uv run pytest packages/examples/tests/test_elastic_rod.py packages/examples/tests/test_elastic_rod_verification.py
```

## Preview example: engineering verification

[Constitutive synthesis](src/examples/engineering_verification.py) and
[scalar model verification](src/examples/engineering_models.py) demonstrate
exact identification, incomplete physical information and incorrect equations.
See the [worked examples](../../docs/preview-features/engineering-verification.md)
for assumptions and limitations.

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

## Interactive notebooks (pilot)

[Try the optional marimo notebooks](notebooks/README.md) for springs, battery
mission uncertainty and the experimental elastic rod. The existing worked
examples remain the canonical documentation.
