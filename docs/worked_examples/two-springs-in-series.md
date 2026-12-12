# Two springs in series

Model two linear springs with one reusable component, then ask for force or
extension without rewriting the equations.

```mermaid
flowchart LR
    support[Fixed support] --- s1["Spring 1: k₁, x₁"]
    s1 --- joint[Intermediate joint]
    joint --- s2["Spring 2: k₂, x₂"]
    s2 --- load["Applied load: F"]
```

The springs share a force $F$, obey Hooke's law $F=kx$, and their extensions
add: $x_{total}=x_1+x_2$.

<!-- markdown-exec: hidden setup -->

```python exec="on" session="springs"
import matplotlib

# markdown-exec runs code in a worker thread.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from bilt.units import meter, newton


from runpy import run_path

helpers = run_path("scripts/docs_examples.py")
load_model = helpers["load_model"]
render_plot = helpers["render_plot"]
```

## 1. Define a reusable spring

The aliases describe physical dimensions, not fixed units. Hooke's law
does not designate any particular value as the output.

<!-- model-source: start -->

```python exec="off"
from typing import Annotated

from bilt import Implementation, Interface, Quantity, equation, field, system
from bilt.units import meter, newton
from bilt.units.dimensions import FORCE, LENGTH


Stiffness = Annotated[Quantity, FORCE / LENGTH]
Length = Annotated[Quantity, LENGTH]
Force = Annotated[Quantity, FORCE]


@system
class Spring(metaclass=Interface):
    stiffness: Stiffness = field()
    extension: Length = field()
    force: Force = field()


@equation
def hookes_law(
    stiffness: Stiffness,
    extension: Length,
    force: Force,
) -> bool:
    return force == stiffness * extension


linear_spring = Implementation(
    Spring,
    [hookes_law],
)
```

## 2. Connect two springs

The parent exposes stiffnesses, extensions and the common force. Each
connection equation ties one parent value to a child port. Both children
reuse the same spring implementation.

```python exec="off"
@system
class DoubleSpring(metaclass=Interface):
    first_stiffness: Stiffness = field()
    second_stiffness: Stiffness = field()

    first_extension: Length = field()
    second_extension: Length = field()
    total_extension: Length = field()

    force: Force = field()
```

```mermaid
flowchart LR
    force["Series force F"] --> s1["Spring 1: F = k₁ x₁"]
    force --> s2["Spring 2: F = k₂ x₂"]

    s1 --> x1["Extension x₁"]
    s2 --> x2["Extension x₂"]

    x1 --> sum["x_total = x₁ + x₂"]
    x2 --> sum
    sum --> total["Total extension"]
```

```python exec="off"
@equation
def first_stiffness_connection(
    first_stiffness: Stiffness,
    first: Spring,
) -> bool:
    return first_stiffness == first.stiffness


@equation
def first_extension_connection(
    first_extension: Length,
    first: Spring,
) -> bool:
    return first_extension == first.extension


@equation
def first_force_connection(
    force: Force,
    first: Spring,
) -> bool:
    return force == first.force


@equation
def second_stiffness_connection(
    second_stiffness: Stiffness,
    second: Spring,
) -> bool:
    return second_stiffness == second.stiffness


@equation
def second_extension_connection(
    second_extension: Length,
    second: Spring,
) -> bool:
    return second_extension == second.extension


@equation
def second_force_connection(
    force: Force,
    second: Spring,
) -> bool:
    return force == second.force


@equation
def total_extension_relation(
    first_extension: Length,
    second_extension: Length,
    total_extension: Length,
) -> bool:
    return total_extension == first_extension + second_extension
```

Bind the two child implementations and the parent relationships:

```python exec="off"
double_spring = Implementation(
    DoubleSpring,
    [
        first_stiffness_connection,
        first_extension_connection,
        first_force_connection,
        second_stiffness_connection,
        second_extension_connection,
        second_force_connection,
        total_extension_relation,
    ],
    internal_implementations={
        "first": linear_spring,
        "second": linear_spring,
    },
)
```

<!-- model-source: end -->

<!-- markdown-exec: hidden setup -->

```python exec="on" session="springs"
model_module = load_model(
    "docs/worked_examples/two-springs-in-series.md",
)

DoubleSpring = model_module.DoubleSpring
double_spring = model_module.double_spring
```

## 3. Evaluate in three directions

Use stiffnesses of 100 and 300 N/m in all three cases. Change only the known
value; Bilt chooses the calculation.

```python exec="on" source="above" session="springs"
stiffnesses = {
    "first_stiffness": 100.0 * newton / meter,
    "second_stiffness": 300.0 * newton / meter,
}

with double_spring:
    forward_case = DoubleSpring(**stiffnesses, first_extension=0.075 * meter)
    force = forward_case.force
    total_extension = forward_case.total_extension

    reverse_case = DoubleSpring(**stiffnesses, force=7.5 * newton)
    first_extension = reverse_case.first_extension
    second_extension = reverse_case.second_extension

    coupled_case = DoubleSpring(**stiffnesses, total_extension=0.1 * meter)
    coupled_force = coupled_case.force
    coupled_first = coupled_case.first_extension
    coupled_second = coupled_case.second_extension

print(f"Forward: {force.convert_to(newton).value:.3f} N, {total_extension.convert_to(meter).value:.3f} m")
print(f"Reverse: {first_extension.convert_to(meter).value:.3f} m, {second_extension.convert_to(meter).value:.3f} m")
print(f"Coupled: {coupled_force.convert_to(newton).value:.3f} N")
```

| Known additional value | Requested output | Result |
| --- | --- | --- |
| First extension: 0.075 m | Force, total extension | 7.5 N, 0.100 m |
| Force: 7.5 N | Individual extensions | 0.075 m, 0.025 m |
| Total extension: 0.100 m | Force and individual extensions | 7.5 N, 0.075 m, 0.025 m |

With force supplied, each child can be evaluated independently:

```mermaid
flowchart LR
    force["Known series force F"] --> spring1["Spring 1: known k₁"]
    force --> spring2["Spring 2: known k₂"]

    spring1 --> x1["Solve x₁ = F / k₁"]
    spring2 --> x2["Solve x₂ = F / k₂"]

    x1 --> total["Add extensions: x_total = x₁ + x₂"]
    x2 --> total
```

With only total extension supplied, force and the two extensions depend on
one another. Bilt discovers and solves the coupled linear block:

```mermaid
flowchart TD
    given["Known: total extension and both stiffnesses"] --> balance["Parent: x_total = x₁ + x₂"]
    balance <--> first["First child: F = k₁ x₁"]
    balance <--> second["Second child: F = k₂ x₂"]
    first --- force["One shared unknown force F"]
    second --- force
```

## 4. Check the result

The series-spring formula gives an independent reference:

\[
F=\frac{x_{total}}{1/k_1+1/k_2},\qquad x_1=F/k_1,\qquad x_2=F/k_2
\]

```python exec="on" source="above" session="springs"
expected_force = 0.1 / (1.0 / 100.0 + 1.0 / 300.0)
np.testing.assert_allclose(coupled_force.convert_to(newton).value, expected_force, rtol=2e-5)
np.testing.assert_allclose(
    [coupled_first.convert_to(meter).value, coupled_second.convert_to(meter).value],
    [expected_force / 100.0, expected_force / 300.0],
    rtol=2e-5,
)
assert np.isclose((coupled_first + coupled_second).convert_to(meter).value, 0.1)
```

The force-extension plot shows the same operating force at different
extensions. Plotting code is ordinary Python, not part of the model.

```python exec="on" html="on" source="above" session="springs"
extension_m = np.linspace(0.0, 0.10, 100)
first_stiffness_n_per_m = forward_case.first_stiffness.convert_to(newton / meter).value
second_stiffness_n_per_m = forward_case.second_stiffness.convert_to(newton / meter).value

plt.plot(
    extension_m,
    first_stiffness_n_per_m * extension_m,
    label=f"Spring 1: k = {first_stiffness_n_per_m:g} N/m",
)
plt.plot(
    extension_m,
    second_stiffness_n_per_m * extension_m,
    label=f"Spring 2: k = {second_stiffness_n_per_m:g} N/m",
)

plt.scatter(
    [forward_case.first_extension.convert_to(meter).value],
    [force.convert_to(newton).value],
)
plt.scatter(
    [forward_case.second_extension.convert_to(meter).value],
    [force.convert_to(newton).value],
)

plt.xlabel("Extension (m)")
plt.ylabel("Force (N)")
plt.title("Two spring force-extension relationships")
plt.legend()
print(render_plot())
```

Try changing either stiffness or the supplied total extension. No equation
or implementation needs to change.

**Key point:** reuse component physics, connect child ports through equations,
and vary the known inputs to select forward, inverse or simultaneous evaluation.

[Systems of systems](../guide/systems-of-systems.md) · [Coupled systems](../guide/coupled-systems.md) · [Recuperated gas turbine](recuperated-gas-turbine.md)
