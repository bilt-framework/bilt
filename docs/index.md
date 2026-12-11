# Bilt

Bilt is a Python framework for scientific and engineering modelling. Define systems and relationships, supply known values, and request the result you need. Bilt finds a supported calculation, including across reusable subsystems.

## Start here

**[Build your first Bilt model](getting-started/first-model.md)** — set up a Python project, define a system and an equation, then answer two different questions with the same model.

**Upgrading an existing project?** See the [Bilt 0.5 migration guide](getting-started/migrate-0.5.md) for breaking API changes, automated migration and validation.

Match the documentation to your installed Bilt version. The root site follows the latest stable release; the preview channel is available for a newer published release candidate; the development channel follows `main`. The site navigation identifies the active channel and links to other available versions. Consult the corresponding Git tag for older pinned versions.

If you already have experience with equation-oriented modelling, you can jump to the [user guide](#user-guide), [worked examples](#worked-examples) or [API reference](#api-reference).

## User guide

The guide introduces Bilt's ideas and shows how to use its modelling features:

- [Modelling with Bilt](guide/modelling-philosophy.md) — why relationships are kept separate from computation.
- [Systems and values](guide/systems-and-values.md) — declare model interfaces.
- [Equations and acausal modelling](guide/equations-and-acausal-modelling.md) — express relationships that can answer different questions.
- [Transforms and implementations](guide/transforms-and-implementations.md) — use directed calculations and choose implementations.
- [Models to computation](guide/models-to-computation.md) — understand how Bilt chooses a calculation.
- [Axes, domains and tensors](guide/dimensions-domains-and-tensors.md) — work with named axes and broadcasting.
- [Systems of systems](guide/systems-of-systems.md) — compose reusable models.
- [Coupled systems](guide/coupled-systems.md) — solve supported simultaneous linear equations.
- [Backends](guide/backends.md) — use Python and JAX.
- [Units](guide/units.md) — use physical quantities and dimensional analysis.

## Worked examples

Choose an example by the modelling capability you want to learn. The first two
are short tutorials; the others are more complete engineering applications.

| Capability | Example | What to try |
| --- | --- | --- |
| Forward and inverse calculations | [First model](getting-started/first-model.md) | Change which two of distance, speed and time are known. |
| Physical quantities and dimensions | [Units in models](guide/units.md) | Use equivalent units and evaluate the same model over a named axis. |
| Reusable subsystems and coupled linear equations | [Two springs in series](worked_examples/two-springs-in-series.md) | Supply total extension and solve for force and individual extensions. |
| Hierarchical thermodynamic models | [Two-shaft gas turbine](worked_examples/two-shaft-gas-turbine.md) | Compare forward and inverse shaft-power calculations. |
| Coupled thermal feedback | [Recuperated gas turbine](worked_examples/recuperated-gas-turbine.md) | Solve the exhaust heat-recovery loop simultaneously. |
| Named-axis broadcasting and uncertainty propagation | [Battery-electric mission uncertainty analysis](worked_examples/battery-electric-mission-model-with-quasi-monte-carlo-broadcasting.md) | Vary route, payload and uncertain technology assumptions independently. |
| Backend selection and compilation | [Compiling a Bilt model with JAX](worked_examples/compiling-a-bilt-model-with-JAX.md) | Compare numerical outputs and distinguish compilation from warm execution. |

The documentation build executes the runnable examples and checks their results.
The source repository also contains a small
[engineering example workspace](https://github.com/bilt-framework/bilt/tree/main/packages/examples)
for experimental components. It currently contains plain Python heat-exchanger
geometry helpers, not a complete Bilt heat-exchanger model. Its README explains
how to run the workspace tests.

## API reference

Look up precise declarations, supported operations and limitations:

- [Systems and implementations](api/systems.md)
- [Equations and transforms](api/relationships.md)
- [Units](api/units.md)
- [Quantity annotations and typing](api/quantity-annotations.md)
- [Tensors](api/tensors.md)
- [Backends](api/backends.md)

## Preview features

[Preview features](preview-features/index.md) are experimental capabilities
available by explicit opt-in in this version of Bilt. Their documentation is
separate from the stable API reference and from the release-candidate site.

- [Coordinate connectivity](preview-features/coordinate-connectivity.md)
- [Symbolic differentiation](preview-features/symbolic-derivatives.md)
- [Conservation verification](preview-features/conservation-verification.md)

## Tools and configuration

- [Check model definitions](check.md) — use `bilt check` in your project or CI.
- [Ruff configuration](config.md#ruff) — keep imports needed by Bilt's runtime annotations.
