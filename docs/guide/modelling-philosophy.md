# Modelling philosophy

Bilt is a Python framework for scientific and engineering models built from
equations and reusable systems. Describe the relationships once, preserve their
mathematical structure, and use that structure to calculate, inspect and reason
about the model.

An engineering model is more than a way to produce numbers. It represents
relationships, assumptions and physical knowledge that we want to understand
and investigate.

## 1. Why we built Bilt

We developed Bilt at the [Aviation Impact Accelerator](https://aiazero.org/) at
the Whittle Laboratory, University of Cambridge. Our work involves low-order
models of interacting systems: models that capture important behaviour and
trade-offs while remaining practical for broad scenario analysis.

Given an energy supply, what can an aircraft achieve? Given a flight
requirement, what energy supply and infrastructure would it need? The
relationships overlap, but the known quantities and the questions change.

We also need to connect models, compare technologies and replace assumptions
without repeatedly rewriting the surrounding calculations. Engineers and
scientists who are not software specialists should be able to develop these
models and understand what they are doing.

These needs are not unique to aviation. They arise in thermodynamics, mechanics,
chemical processes, electrical networks and many other engineering disciplines.
Bilt is designed for general scientific and engineering problems.

## 2. A relationship can answer more than one question

Consider a relationship between useful power, efficiency, fuel flow and fuel
heating value:

\[
P = \eta\,\dot m\,H
\]

If we know fuel flow, efficiency and heating value, we can calculate power.
If we know required power instead, with efficiency and heating value unchanged,
we can calculate fuel flow where the rearrangement is well defined.

In procedural code we usually choose a direction when writing a function.
Changing the question can mean writing another function and reorganising
the calculations around it. Bilt keeps equations as relationships instead.

> The model describes the available relationships. The request determines the computation.

Some calculations have a natural direction. A numerical routine or empirical
correlation may calculate one output from particular inputs. Bilt represents
these as **transforms**, which can be combined with equations.

Equations are usable in the directions Bilt supports; not every relationship
is invertible or every coupled system solvable. See
[equations and acausal modelling](equations-and-acausal-modelling.md).

## 3. Separate description, planning and execution

| Layer | Responsibility |
| --- | --- |
| Modelling | Describe systems, quantities and relationships in Python. |
| Analysis and planning | Find a supported route from known values to the requested output. |
| Execution | Carry out the resulting plan using a backend. |

The modeller defines the engineering meaning. Bilt handles dependency ordering,
supported equation rearrangements, coupled linear solves and tensor alignment
when constructing a calculation.

```mermaid
flowchart TD
    M["Systems and relationships"] --> A["Analysis and planning"]
    Q["Known values and requested output"] --> A
    A --> P["Executable plan"]
    P --> E["Execution"]
    B["Python or JAX backend"] --> E
    E --> R["Requested result"]
```

The same model can support different analyses without prescribing a separate
calculation sequence for each. Particular numerical methods may still need
a solver or routine supplied through a transform.

Separating these responsibilities also lets modelling interfaces, planning
algorithms and backends develop independently while preserving model meaning.
See [from models to computation](models-to-computation.md).

## 4. Keep the structure close to the engineering

A **system** defines a meaningful boundary and the quantities it exposes.
An **implementation** supplies equations, transforms and internal subsystems.

An aircraft model might contain propulsion and energy-storage systems. Their
connections express shared quantities and constraints. Bilt can solve supported
coupled linear equations across subsystem boundaries without the modeller
having to flatten the model or assemble its matrix.

The same boundary can support different implementations: a simple efficiency
relationship or a more detailed component model, for example. If they honour
the same interface and conventions, we can compare them within the surrounding
model.

Choosing an implementation selects the relationships and assumptions.
Choosing an execution backend selects how the calculation runs.

See [composing reusable systems](systems-of-systems.md) and
[coupled systems](coupled-systems.md).

## 5. Give quantities and arrays meaning

Physical dimensions describe what quantities measure. Units provide scales
for their numerical values. Bilt checks dimensional consistency and converts
compatible units.

Array axes also carry meaning. A quantity may vary over time, location,
technology or scenario. Named axes and domains tell Bilt how to align and
broadcast values, rather than leaving their relationships implicit in
positional reshaping.

The modeller supplies the physical and domain meaning; Bilt handles the
corresponding computational mechanics.

See [units](units.md) and [axes, domains and tensors](dimensions-domains-and-tensors.md).

## 6. Make the model open to inspection

A model's mathematical structure is useful even when no numerical result
has been requested. We want to know which relationships contribute to a
calculation, why a route was chosen and what assumptions it depends on.

When a request cannot be satisfied, we want to distinguish missing information,
inconsistent relationships and calculations Bilt does not support. When it
succeeds, we still want to understand the result. A fuller public interface
for inspecting planning decisions remains a design goal.

The same principle motivates mathematical verification and constitutive
identification: can we establish that a physical expectation follows from
a model, or determine whether the available physical constraints are
sufficient to specify a constitutive law? These are research directions
with experimental implementations, not unrestricted stable capabilities.
See the [preview features](../preview-features/index.md).

## 7. Distinguish calculation from correctness

A successful calculation is not sufficient evidence of a correct model.

| Question | Evidence |
| --- | --- |
| Are the model definitions and dimensions consistent? | Construction and model checks |
| Is there a supported route to the requested result? | Structural analysis |
| Does the calculation succeed for the supplied inputs? | Numerical evaluation and residual checks |
| Does an independently justified property follow from the model? | Mathematical verification |
| Does the model adequately represent the real system? | Analytical benchmarks, experiments, data and domain expertise |

For example, the correct kinetic-energy law and a law missing its factor of
one half have the same dimensions. Both can be evaluated, but only the former
satisfies the classical energy–momentum identity at fixed mass.

Keep the equations defining a model separate from the properties used to
assess it, the assumptions under which those properties apply, and the
observations used to assess physical validity. Adding an expectation as an
equation just to make a check pass defeats the purpose of independent
verification.

Bilt provides [model checking](../check.md) for supported definition and API
errors. Its experimental mathematical verification investigates particular
claims within supported mathematical fragments. Such checks do not guarantee
existence, uniqueness or physical validity. Choosing appropriate relationships,
assumptions and validation evidence remains the modeller's responsibility.

The [tutorials](../index.md#tutorials) introduce these modelling principles
in practice.

[Your first Bilt model](../getting-started/first-model.md) · [Concepts](../index.md#concepts) · [From models to computation](models-to-computation.md)
