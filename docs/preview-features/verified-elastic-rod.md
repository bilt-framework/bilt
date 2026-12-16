# Worked example: energy-based elastic rod (preview)

Combine [spatial modelling](coordinate-connectivity.md),
[symbolic differentiation](symbolic-derivatives.md) and
[mathematical verification](property-declarations.md) to solve an elastic rod.
Verify the local material law before solving, then compare the spatial result
against an analytical solution. No stiffness or incidence matrix is supplied.

The runnable example uses the engineering examples workspace in a Bilt source
checkout. From the repository root, run `uv sync --locked --all-extras --all-groups`.
The main modules are
[`elastic_rod.py`](https://github.com/bilt-framework/bilt/blob/main/packages/examples/src/examples/elastic_rod.py)
[`elastic_rod_verification.py`](https://github.com/bilt-framework/bilt/blob/main/packages/examples/src/examples/elastic_rod_verification.py)
and [`elastic_rod_certificate.py`](https://github.com/bilt-framework/bilt/blob/main/packages/examples/src/examples/elastic_rod_certificate.py).
Both are experimental, not part of the stable API.

## 1. Model the spatial relationships

A straight rod has length 1 m, axial rigidity 1 N and uniform distributed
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

The offsets refer to adjacent node positions. Extension reads the two endpoint
values; equilibrium sums the signed element forces at each node. The local
scalar force law applies to every element.

## 2. Verify the constitutive law before solving

The verifier currently handles scalar equations, not explicit tensor equations.
Use the *same* constitutive equation as the rod together with the scalar
stored-energy equation in a separate element model. Stored energy need not
be an unknown in the spatial linear solve.

Declare properties separately from equations. Assume nonnegative stiffness,
not nonnegative energy.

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

No numerical values are needed. The five local properties are proven under
the stated assumptions. Nonnegative stiffness is not a runtime check or a
proof of strictly positive stiffness and uniqueness.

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

`different` is an exact mismatch; `unknown` means the property was not
proven, not that it was disproven. See [report statuses](property-declarations.md).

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

Each element contributes once with each sign, so the full rod should conserve
force at any resolution. Bilt does **not** yet prove this through the actual
tensor summation; the scalar certificate does not check topology or indexing.

## 5. Solve and validate the actual spatial model

Define a grid of nodes and elements. Prescribe only the two endpoint
displacements and the interior loads with partial tensors. Bilt solves for
the remaining coordinates. With unit axial rigidity, stiffness is 1 N
divided by element spacing. After accepting the local proof reports, reuse
the same equations at several resolutions.

```python exec="on" source="above" session="verified-rod"
import numpy as np
from bilt import PYTHON_BACKEND, coordinate_axis, preview, tensor
from bilt.units import meter, newton
from examples.elastic_rod import ELEMENT, NODE, ElasticRod, elastic_rod


def make_rod(elements: int) -> ElasticRod:
    spacing = 1.0 / elements
    with preview("coordinate_connectivity"):
        return ElasticRod(
            axes=(coordinate_axis(NODE, range(elements + 1)), coordinate_axis(ELEMENT, range(elements))),
            displacement=tensor({0: 0.0, elements: 0.0}, over=NODE, partial=True, unit=meter),
            load=tensor(dict.fromkeys(range(1, elements), spacing), over=NODE, partial=True, unit=newton),
            stiffness=(1.0 / spacing) * newton / meter,
        )


assert report.all_proven and good_balance.all_proven
with PYTHON_BACKEND, elastic_rod():
    for elements in (4, 16, 64):
        rod = make_rod(elements)
        x = np.linspace(0, 1, elements + 1)
        displacement = rod.displacement.values
        load = rod.load.values
        reactions = load[[0, -1]] - 0.5 / elements
        np.testing.assert_allclose(displacement, x * (1 - x) / 2, atol=1e-6)
        np.testing.assert_allclose(reactions, [-0.5, -0.5], atol=1e-6)
        assert abs(float(load.sum())) < 1e-5
        print(f"{elements:2d} elements: max u = {displacement.max():.6f} m")
```

The analytical displacement is $u(x)=x(1-x)/2$ metres for this unit-length
case, with a maximum of 0.125 m at the midpoint.

```python exec="on" html="on" source="above" session="verified-rod"
from runpy import run_path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

dense_x = np.linspace(0, 1, 200)
plt.plot(dense_x, dense_x * (1 - dense_x) / 2, label="Analytical")
plt.scatter(x, displacement, s=12, label="Bilt (64 elements)")
plt.xlabel("Position (m)")
plt.ylabel("Displacement (m)")
plt.legend()
print(run_path("scripts/docs_examples.py")["render_plot"]())
```

The full workspace tests also run the spatial model on JAX and check
element extensions, forces, units and coordinate labels. The endpoint net
loads include half of the neighbouring element's applied distributed load;
subtract that contribution to obtain the support reactions.

```sh
uv run pytest packages/examples/tests/test_elastic_rod.py packages/examples/tests/test_elastic_rod_verification.py
```


## 6. Trace evidence through all five stages

The earlier local proofs and analytical comparison are now complemented by
an independent checker for this particular fixed-end rod. The checker does
not use the compiler to construct its reference matrix.

### Stage 1: mathematical specification

Reuse the local constitutive and force-balance certificates above.
Strictly positive stiffness and both fixed ends imply a unique discrete
solution: the displacement energy Hessian is positive definite.
This is a mathematical argument specific to the rod, not a generic
Bilt uniqueness prover.

### Stage 2: exact affine reference

For element $i$, expand compatibility and constitutive equations to

$
e_i+u_i-u_{i+1}=0,\qquad f_i-ne_i=0.
$

For interior node $i$, the equilibrium residual is

$
p_i-f_{i-1}+f_i=0.
$

At the left endpoint omit the incoming force, and at the right endpoint
omit the outgoing force. Here $n$ is the number of elements. The independent
checker constructs every scalar coefficient as an integer and every full
right-hand side as zero, before prescribed values are eliminated.
This is an exact reference expansion of the stated rod equations, not an
automated proof for arbitrary tensor expressions.

### Stage 3: verify actual assembly

The preview capture API records the actual full coordinate matrix, RHS,
row equation indices, column coordinate positions and prescribed values.
Compare every coefficient and RHS entry exactly against the reference,
using the recorded row/column mappings instead of relying on matrix order.
Check the prescribed zero end displacements and interior loads as well.
This demonstrator uses powers of two so the unit-rod load is exactly
representable in binary floating point.

This checks assembly before route elimination; it does not independently
certify the planner's selected submatrix or projection. The final certificate
below checks the returned quantities against the complete constrained
reference problem instead.

### Stage 4: numerical execution

Capture the actual Python backend solves using
[linear solve diagnostics](linear-solve-diagnostics.md).
Residuals, backward errors and condition estimates refer to the selected
numerical matrices. They are floating-point diagnostics, not proof.

### Stage 5: certify the returned solution

Eliminating element extensions and forces from the reference gives the
interior stiffness matrix $K=n\,\operatorname{tridiag}(-1,2,-1)$ and
right-hand side $h=1/n$ in each row. The fixed ends remove the nullspace.
The matrix inverse is nonnegative (the discrete maximum principle).
Its row sums solve $Kw=\mathbf{1}$, giving $w_i=i(n-i)/(2n)$.
Consequently the maximum row sum is $n/8$ for the even grids used here.

For candidate displacement $\hat u$, compute the reduced residual exactly
using rational representations of the binary floating-point values:

$
\lVert u-\hat u\rVert_\infty
\le \frac{n}{8}\lVert h\mathbf{1}-K\hat u\rVert_\infty.
$

The checker enforces the prescribed boundary values and propagates the
displacement bound through compatibility, the force law and equilibrium,
including each candidate's exact equation defect. Thus extensions, forces
and net nodal loads have their own absolute error bounds. The trust base
is Python rational arithmetic, the reference equations and the mathematical
inverse bound, not the numerical solver. This is a rod-specific certificate,
not a general rigorous linear algebra backend.

For the continuum displacement, the exact nodal solution is quadratic.
Piecewise-linear interpolation introduces a separate error bounded by
$h^2/8$ between nodes. Adding the certified nodal displacement error gives
a bound on the continuum displacement of the reconstructed numerical rod.
It does not validate the physical applicability of the continuum model.

~~~python exec="on" source="above" session="verified-rod"
from examples.elastic_rod_certificate import verify_fixed_end_rod

for elements in (4, 16):
    evidence = verify_fixed_end_rod(elements)
    assert evidence.material.all_proven and evidence.balance.all_proven
    assert evidence.assembly_matches and all(evidence.assembly_matches)
    certificate = evidence.certificate
    print(f"{elements} elements")
    print("  exact nodal error bound:", certificate.displacement_error, "m")
    print("  exact continuum error bound:", certificate.continuum_displacement_error, "m")
    print("  solve reports:", len(evidence.numerical_solves))
~~~

The printed bounds are exact rational numbers, not rounded estimates.
The adversarial tests deliberately corrupt an assembled coefficient and
a candidate solution to check that the evidence distinguishes the two.

~~~sh
uv run pytest packages/examples/tests/test_elastic_rod_certificate.py
~~~


## What has been established?

| Check | Evidence |
| --- | --- |
| Local energy-force identity and sign properties | Conditional exact scalar certificates |
| Two-end force balance | Exact scalar conservation certificate |
| Full coordinate assembly | Exact comparison with independent scalar affine reference on the captured grids |
| Actual numerical linear solve | Floating-point residual, backward error and conditioning diagnostics |
| Full returned discrete solution | Exact rational error bounds specific to the fixed-end rod |
| Continuum displacement reconstruction | Certified nodal error plus analytical interpolation error |
| Uniqueness for strictly positive stiffness and fixed ends | Mathematical argument, not a general Bilt uniqueness certificate |

The local proofs alone do not establish full-grid correctness. The concrete assembly and solution checks supply additional, separately scoped evidence. See the
[verification limits](property-declarations.md) and
[spatial solver limits](coordinate-connectivity.md).
