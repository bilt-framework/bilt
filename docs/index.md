# Bilt

## Scientific and engineering modelling

**Describe physical relationships. Compose reusable systems. Analyse their mathematical structure.**

Bilt is a Python framework for equation-oriented modelling. Define what you know,
request the quantity you need, and let Bilt find a supported calculation.
The same model can answer forward and inverse questions without separate
implementations for each direction.

[Build your first model](getting-started/first-model.md){ .md-button .md-button--primary }
[Explore engineering examples](#worked-examples){ .md-button }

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

<div class="grid cards" markdown>

- **Learn Bilt**

    Start with a small Python model and ask two different questions.

    [First model](getting-started/first-model.md) · [Modelling philosophy](guide/modelling-philosophy.md)

- **Build engineering models**

    Combine physical equations, directed calculations and reusable subsystems.

    [User guide](#user-guide) · [Worked examples](#worked-examples)

- **Find an API**

    Look up declarations, physical quantities, tensors and execution backends.

    [API reference](#api-reference) · [Model checking](check.md)

- **Explore the research**

    Investigate symbolic differentiation, spatial modelling and mathematical verification.

    [Experimental preview features](#preview-features)

</div>

## Worked examples

Move from small coupled systems to thermodynamic applications, uncertainty
propagation and compiled execution. Each example explains the modelling
decisions as well as the code.

<div class="grid cards" markdown>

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

</div>

## User guide

| Topic | Start here |
| --- | --- |
| Modelling foundations | [Systems and values](guide/systems-and-values.md), [equations](guide/equations-and-acausal-modelling.md), [transforms and implementations](guide/transforms-and-implementations.md) |
| Physical quantities and data | [Units and dimensions](guide/units.md), [axes and tensors](guide/dimensions-domains-and-tensors.md) |
| System composition | [Systems of systems](guide/systems-of-systems.md), [coupled systems](guide/coupled-systems.md) |
| Computation and execution | [Models to computation](guide/models-to-computation.md), [Python and JAX](guide/backends.md) |

## Preview features

### Beyond numerical modelling

Experimental features in this version extend equation-oriented modelling
to symbolic derivation and mathematical reasoning. They require explicit
opt-in and may change before becoming stable.

For example, the kinetic-energy law $E=mv^2/2$ should satisfy the independent
energy–momentum identity $\partial E/\partial v=mv$ at fixed mass.
An incorrect coefficient can pass dimensional checking but fail this identity.

<div class="grid cards" markdown>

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

</div>

Explore the [engineering demonstrators](preview-features/engineering-verification.md),
[mathematical foundations](preview-features/verification-theory.md) and
[computer science research perspective](preview-features/verification-implementation.md).
See the [preview feature guide](preview-features/index.md) for opt-in instructions.

Verification is conditional on the supplied equations, assumptions and
supported mathematical fragment. It does not establish complete physical validity.

## API reference

[Systems and implementations](api/systems.md) · [Equations and transforms](api/relationships.md) ·
[Units](api/units.md) · [Quantity annotations and typing](api/quantity-annotations.md) ·
[Tensors](api/tensors.md) · [Backends](api/backends.md)

## Tools and configuration

Use [model checking](check.md) (`bilt check .`) to detect supported
model-definition and API errors, or configure [Ruff](config.md#ruff) to
preserve imports needed by runtime annotations.

## Versions and project

Choose documentation matching your installed version: the root site follows
the latest stable release, the release-candidate site follows a newer published
candidate when available, and the development site follows `main`.
Use the version links in the site navigation or consult the corresponding Git tag.

Upgrading? See the [Bilt 0.5 migration guide](getting-started/migrate-0.5.md).
The [engineering examples workspace](https://github.com/bilt-framework/bilt/tree/main/packages/examples)
contains source implementations and tests, including experimental demonstrators.

Bilt is developed at the [Aviation Impact Accelerator, University of Cambridge](https://aiazero.org/).
Questions and suggestions are welcome in [GitHub discussions](https://github.com/bilt-framework/bilt/discussions).
