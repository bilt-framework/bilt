# Worked example: verifying an elastic rod (preview)

This example combines [coordinate connectivity](coordinate-connectivity.md),
[local symbolic differentiation](symbolic-derivatives.md) and
[mathematical property verification](property-declarations.md).
It distinguishes mathematical evidence obtained **before numerical execution**
from checks of computed results. No stiffness matrix or incidence matrix
is supplied by the modeller.

The runnable example uses the engineering examples workspace in a Bilt source
checkout. From the repository root, run `uv sync --locked --all-extras --all-groups`.
The two modules are
[`elastic_rod.py`](https://github.com/bilt-framework/bilt/blob/main/packages/examples/src/examples/elastic_rod.py)
and
[`elastic_rod_verification.py`](https://github.com/bilt-framework/bilt/blob/main/packages/examples/src/examples/elastic_rod_verification.py).
Both are experimental, not part of the stable API.

## 1. Model the spatial relationships

A straight rod has unit length, axial rigidity 1 N and uniform distributed
axial loading 1 N/m. Its ends are fixed. At each element the extension is
the difference of its endpoint displacements, and the force is the
derivative of the elastic energy with respect to extension at fixed
stiffness.

```mermaid
flowchart LR
    left["Fixed: u = 0"] --- a["Element"] --- b["Interior node"] --- c["Element"] --- right["Fixed: u = 0"]
    load["Prescribed interior load"] --> b
```

The implementation uses these three equations (the physical dimension and
domain annotations are defined in the source module):

```python exec="off"
with preview("coordinate_connectivity"):

    @equation
    def compatibility(displacement: Displacement, extension: ElementExtension) -> bool:
        return extension == displacement.sel(NODE, RIGHT) - displacement.sel(NODE, LEFT)

    @equation
    def equilibrium(force: ElementForce, load: NodalLoad) -> bool:
        return load == force.sum(ELEMENT, group_by=RIGHT, into=NODE) - force.sum(ELEMENT, group_by=LEFT, into=NODE)


@equation
def constitutive(force: LocalForce, stiffness: Stiffness, extension: LocalExtension) -> bool:
    return force == grad(
        0.5 * stiffness * extension**2, wrt=extension, independent=(stiffness, extension), preview=True
    )
```

The offsets refer to adjacent node positions, not their labels. The
compatibility and equilibrium operators are a gather and its signed
transpose. The force law is a local scalar derivative applied over all
elements; it is not a tensor Jacobian.

## 2. Verify the constitutive law before solving

The property verifier currently accepts scalar-compatible polynomial
equations, not explicit tensor equations. Use the *same* constitutive
equation object as the spatial model, together with the scalar stored-energy
equation, in a separate scalar element implementation. The energy equation
is not inserted into the spatial linear solve.

Declare the expectations independently of the equations. In particular,
do not assume that energy is nonnegative; assume only that the independent
stiffness is nonnegative.

```python exec="on" source="above" session="verified-rod"
from examples.elastic_rod_verification import element_model
from bilt.verification import verify_properties
from bilt.verification.properties import (
    BoundaryValue,
    Convexity,
    DifferentialIdentity,
    Monotonicity,
    NonNegative,
)

properties = (
    DifferentialIdentity("energy", "extension", "force", ("stiffness",)),
    NonNegative("energy"),
    Convexity("energy", ("extension",), ("stiffness",)),
    BoundaryValue("energy", (("extension", 0),), 0, ("stiffness",)),
    Monotonicity("force", "extension", ("stiffness",)),
)
report = verify_properties(
    element_model(),
    properties,
    independent=frozenset({"extension", "stiffness"}),
    assumptions={"stiffness": "nonnegative"},
    preview=True,
)
assert report.all_proven
for result in report.results:
    print(type(result.property).__name__, result.status)
```

No numerical extension or stiffness value is needed. The report proves
the local energy-force identity, nonnegative stored energy, scalar
convexity, zero reference energy and nondecreasing force. These statements
are conditional on the specified domain and assumptions; the sign
assumption is not a runtime restriction or a proof that a supplied stiffness
is positive. Nonnegative stiffness alone does not imply uniqueness.

## 3. Introduce deliberate mistakes

Changing a sign preserves dimensional consistency but can break physical
properties. Replace the force law with its negative, or negate the stored
energy while keeping the original force law. Also try withholding the
stiffness sign assumption.

```python exec="on" source="above" session="verified-rod"
from examples.elastic_rod_verification import negative_energy_model, reversed_force_model

cases = {
    "reversed force": verify_properties(
        reversed_force_model(),
        properties,
        independent=report.independent,
        assumptions={"stiffness": "nonnegative"},
        preview=True,
    ),
    "negative energy": verify_properties(
        negative_energy_model(),
        properties,
        independent=report.independent,
        assumptions={"stiffness": "nonnegative"},
        preview=True,
    ),
    "no sign assumption": verify_properties(
        element_model(),
        properties,
        independent=report.independent,
        preview=True,
    ),
}
for name, check in cases.items():
    assert not check.all_proven
    print(name, ", ".join(result.status for result in check.results))
```

| Property | Correct | Reversed force | Negative energy | No sign assumption |
| --- | --- | --- | --- | --- |
| Energy-force identity | proven | different | different | proven |
| Nonnegative energy | proven | proven | unknown | unknown |
| Convex energy | proven | proven | unknown | unknown |
| Zero reference energy | proven | proven | proven | proven |
| Nondecreasing force | proven | unknown | proven | unknown |

A formal `different` result is an exact mismatch, not a validated
counterexample on a feasible physical domain. A sign check returning
`unknown` means the sufficient proof test did not establish the property;
it is not a certificate of a violation. The caller decides whether the
report is sufficient to proceed.

## 4. Check local conservation

For one element, the left and right contributions have opposite signs.
Their sum must vanish independently of the force magnitude.
The scalar illustration has the same sign convention as the rod's
grouped summation, but is a separate two-end model, not a proof of the
actual tensor scatter operation.

```python exec="on" source="above" session="verified-rod"
from examples.elastic_rod_verification import end_force_model, verify_end_forces

good_balance = verify_end_forces(end_force_model())
bad_balance = verify_end_forces(end_force_model(wrong_sign=True))
assert good_balance.all_proven
assert bad_balance.results[0].status == "unknown"
print("Correct endpoint signs:", good_balance.results[0].status)
print("Wrong endpoint signs:", bad_balance.results[0].status)
print("Certificate equations:", sorted(good_balance.results[0].source_equations))
```

In the full rod, each element contributes once with each sign, so a
mathematical argument gives global cancellation irrespective of the
resolution. Bilt's current scalar conservation verifier does **not**
yet certify this lifting through grouped summation. In particular, a
scalar certificate does not verify that the implemented gather/scatter
topology or indexing is correct.

## 5. Solve and validate the actual spatial model

The endpoint displacements and interior loads are partial tensors. Each
element has stiffness equal to axial rigidity divided by element spacing.
The unknown endpoint net forces and interior displacements are solved
without inserting missing values or prescribing an order of operations.

Run the actual model only after the local reports meet the chosen
acceptance criterion. Reuse the same traced implementation at several
resolutions.

```python exec="on" source="above" session="verified-rod"
import numpy as np
from bilt import PYTHON_BACKEND
from examples.elastic_rod import elastic_rod, fixed_end_rod

assert report.all_proven and good_balance.all_proven
with PYTHON_BACKEND, elastic_rod():
    for elements in (4, 16, 64):
        rod = fixed_end_rod(elements)
        x = np.linspace(0, 1, elements + 1)
        displacement = rod.displacement.values
        load = rod.load.values
        reactions = load[[0, -1]] - 0.5 / elements
        np.testing.assert_allclose(displacement, x * (1 - x) / 2, atol=1e-6)
        np.testing.assert_allclose(reactions, [-0.5, -0.5], atol=1e-6)
        assert abs(float(load.sum())) < 1e-5
        print(f"{elements:2d} elements: max u = {displacement.max():.6f} m")
```

The full workspace tests also run the spatial model on JAX and check
element extensions, forces, units and coordinate labels. The endpoint net
loads include half of the neighbouring element's applied distributed load;
subtract that contribution to obtain the support reactions.

```sh
uv run pytest packages/examples/tests/test_elastic_rod.py packages/examples/tests/test_elastic_rod_verification.py
```

## What has been established?

| Check | Evidence |
| --- | --- |
| Local energy-force identity and sign properties | Conditional exact scalar certificates |
| Two-end force balance | Exact scalar conservation certificate |
| Global rod conservation | Analytical cancellation argument and numerical tests, not a Bilt tensor certificate |
| Full rod solution at tested resolutions | Structural planning and numerical comparison against the analytical solution |
| Uniqueness for strictly positive stiffness and fixed ends | Mathematical argument, not a Bilt uniqueness certificate |

The example deliberately leaves general tensor conservation proofs, strict
positivity, joint convexity and mesh-independent numerical correctness
outside the current preview. Verification is explicit and does not modify
the equations or automatically block execution.
