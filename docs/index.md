# Bilt

## Scientific and engineering modelling

**Describe physical relationships. Compose reusable systems. Analyse their mathematical structure.**

Bilt is a Python framework for equation-oriented modelling. Define what you know,
request the quantity you need, and let Bilt find a supported calculation.
The same model can answer forward and inverse questions without separate
implementations for each direction.

**[Build your first model](getting-started/first-model.md)** · [Explore engineering examples](#worked-examples)

### One relationship, different questions

Mechanical power relates force and velocity: $P=Fv$. Supply any two
appropriate values and request the third:

| Known quantities | Requested quantity | Result |
| --- | --- | --- |
| $F=10$ N, $v=2$ m/s | Power | $P=20$ W |
| $P=20$ W, $v=2$ m/s | Force | $F=10$ N |
| $P=20$ W, $F=10$ N | Velocity | $v=2$ m/s |

The equation remains unchanged. Inverse calculations require a supported,
well-defined rearrangement. [Learn how equations work](guide/equations-and-acausal-modelling.md).

## Find your starting point

- **Learn Bilt**

    Start with a small Python model and ask two different questions.

    [First model](getting-started/first-model.md) · [Tutorials](#tutorials)

- **Build engineering models**

    Combine physical equations, directed calculations and reusable subsystems.

    [How-to guides](#how-to-guides) · [Worked examples](#worked-examples)

- **Understand Bilt**

    Explore why Bilt separates equations, systems, planning and execution.

    [Concepts](#concepts)

- **Find an API**

    Look up declarations, physical quantities, tensors and execution backends.

    [API reference](#api-reference) · [Model checking](check.md)

- **Explore the research**

    Investigate symbolic differentiation, spatial modelling and mathematical verification.

    [Experimental preview features](#preview-features)

<a id="user-guide"></a>

## Tutorials

After [your first model](getting-started/first-model.md), work through these chapters in order:

1. [Systems and values](guide/systems-and-values.md)
2. [Equations and acausal modelling](guide/equations-and-acausal-modelling.md)
3. [Combining equations and transforms](guide/transforms-and-implementations.md)
4. [Units and dimensions](guide/units.md)
5. [Axes, domains and tensors](guide/dimensions-domains-and-tensors.md)
6. [Composing reusable systems](guide/systems-of-systems.md)
7. [Coupled systems](guide/coupled-systems.md)

<a id="tools-and-configuration"></a>

## How-to guides

- [Migrate to Bilt 0.5](getting-started/migrate-0.5.md)
- [Use Python and JAX backends](guide/backends.md)
- [Check model definitions](check.md) (`bilt check .`)
- [Configure Ruff](config.md#ruff)

## Concepts

- [Modelling philosophy](guide/modelling-philosophy.md)
- [From models to computation](guide/models-to-computation.md)

## API reference

[Systems and implementations](api/systems.md) · [Equations and transforms](api/relationships.md) ·
[Units](api/units.md) · [Quantity annotations and typing](api/quantity-annotations.md) ·
[Tensors](api/tensors.md) · [Backends](api/backends.md)

## Worked examples

Move from small coupled systems to thermodynamic applications, uncertainty
propagation and compiled execution. Each example explains the modelling
decisions as well as the code.

- **[Two springs in series](worked_examples/two-springs-in-series.md)**

    ![Two springs in series carrying a common force](assets/home/springs.svg)

    Supply the total extension and solve for the force and individual extensions.
    Learn subsystem composition and coupled linear equations.

- **[Two-shaft gas turbine](worked_examples/two-shaft-gas-turbine.md)**

    ![Simplified gas turbine flow path with compressor, combustor and two turbines](assets/home/turbine.svg)

    Compose thermodynamic subsystems and compare forward and inverse
    shaft-power calculations.

- **[Recuperated gas turbine](worked_examples/recuperated-gas-turbine.md)**

    Couple exhaust heat recovery to the compressor and combustor model.
    Learn how simultaneous equations resolve thermal feedback.

- **[Battery-electric mission uncertainty analysis](worked_examples/battery-electric-mission-model-with-quasi-monte-carlo-broadcasting.md)**

    ![Conceptual distributions of mission energy across two scenarios](assets/home/uncertainty.svg)

    Vary route, payload and uncertain technology assumptions independently
    using named axes and broadcasting.

- **[Compiling a Bilt model with JAX](worked_examples/compiling-a-bilt-model-with-JAX.md)**

    Compare numerical outputs across backends and distinguish compilation
    cost from repeated execution.

## Preview features

### Beyond numerical modelling

Experimental features in this version extend equation-oriented modelling
to symbolic derivation and mathematical reasoning. They require explicit
opt-in and may change before becoming stable.

For example, the kinetic-energy law $E=mv^2/2$ should satisfy the independent
energy–momentum identity $\partial E/\partial v=mv$ at fixed mass.
An incorrect coefficient can pass dimensional checking but fail this identity.

- **[Symbolic differentiation](preview-features/symbolic-derivatives.md)**

    Derive relationships from energy functions and other physical expressions.

- **[Spatial and network modelling](preview-features/coordinate-connectivity.md)**

    Express connectivity using named coordinates and partially prescribed
    boundary conditions.

    [Energy-based elastic rod](preview-features/verified-elastic-rod.md)

- **[Mathematical verification](preview-features/property-declarations.md)**

    Check mathematical identities, [conservation](preview-features/conservation-verification.md),
    signs and symmetry, and search for validated counterexamples.

- **[Constitutive identification and synthesis](preview-features/constitutive-identification.md)**

    Determine which coefficients follow from physical constraints and
    generate bounded dimensionally compatible candidate laws.

Explore the [engineering demonstrators](preview-features/engineering-verification.md),
[mathematical foundations](preview-features/verification-theory.md) and
[computer science research perspective](preview-features/verification-implementation.md).
See the [preview feature guide](preview-features/index.md) for opt-in instructions.

Verification is conditional on the supplied equations, assumptions and
supported mathematical fragment. It does not establish complete physical validity.

## Versions and project

Choose documentation matching your installed version using the version selector.
The root site and `stable/` follow the latest stable release. Published stable
releases from 0.5.0 have their own version-specific URLs, `preview/` follows a
newer published release candidate when available, and `dev/` follows `main`.
The version links in the site navigation also work without JavaScript.

Upgrading? See the [Bilt 0.5 migration guide](getting-started/migrate-0.5.md).
The [engineering examples workspace](https://github.com/bilt-framework/bilt/tree/main/packages/examples)
contains source implementations and tests, including experimental demonstrators.

Bilt is developed at the [Aviation Impact Accelerator, University of Cambridge](https://aiazero.org/).
Questions and suggestions are welcome in [GitHub discussions](https://github.com/bilt-framework/bilt/discussions).
