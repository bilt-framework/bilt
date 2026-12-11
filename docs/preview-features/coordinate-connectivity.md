# Coordinate connectivity (preview)

Enable the `coordinate_connectivity` [preview feature](index.md) to use the
experimental tensor extensions described here. The [stable tensor API](../api/tensors.md)
remains available without opt-in.

## Coordinate-labelled tensors

Enable `preview("coordinate_connectivity")` when constructing tensors from a
mapping of coordinate labels to scalar values on a single named axis.

```python exec="on" source="above"
from bilt import axis, coordinate_axis, preview, tensor

node = axis("node")
with preview("coordinate_connectivity"):
    values = tensor({"left": 2.0, "right": 3.0}, over=node)

assert values.coordinate_axes == (coordinate_axis(node, ("left", "right")),)
```

The mapping order determines the initial coordinate order. During evaluation,
labelled tensors sharing an axis must have the same complete set of labels;
they align to the order established by the evaluation, rather than by raw
array position. Unlabelled tensors continue to use positional alignment.
Results retain the coordinate metadata of their bound axes, and unit
conversion preserves it. Existing scalar coordinate selection can use the
labels supplied by a mapping tensor.

Opt-in is needed only for mapping construction, not for evaluating a model
with an already constructed labelled tensor. Ordinary tensor construction,
positional selection and reductions remain unchanged.

## Coordinate gather

With `preview("coordinate_connectivity")` enabled at equation definition,
`x.sel(source_axis, references)` accepts a captured one-dimensional tensor of
coordinate labels on a distinct result axis. Each result coordinate selects
one source coordinate; repeated references are allowed. Both axes must be
bound before evaluation. The operation retains other axes and is lowered to
a gather, not a dense connectivity matrix.

```python exec="off"
from bilt import Tensor, axis, equation, preview, tensor

node = axis("node")
element = axis("element")
left = tensor(["n0", "n1"], over=element)

with preview("coordinate_connectivity"):

    @equation
    def gather(u: Tensor, selected: Tensor) -> bool:
        return selected == u.sel(node, left)
```

The reference tensor is fixed at tracing time. Its labels must resolve
against the bound source coordinates; the result axis must have one
coordinate per reference. The traced equation can be evaluated outside
the preview context. Runtime topology and same-axis shifts are unsupported.

## Grouped summation

With `preview("coordinate_connectivity")` enabled during equation tracing,
`x.sum(source, group_by=references, into=destination)` sums contributions
from a source axis into a distinct destination axis. The captured reference
tensor has one destination label per source coordinate. Repeated
destinations accumulate and empty groups contribute zero. Other axes
are preserved.

```python exec="off"
from bilt import Tensor, axis, equation, preview, tensor

element = axis("element")
node = axis("node")
left = tensor(["n0", "n1"], over=element)

with preview("coordinate_connectivity"):

    @equation
    def scatter(force: Tensor, load: Tensor) -> bool:
        return load == force.sum(element, group_by=left, into=node)
```

The destination coordinate axis must be bound before evaluation.
The reference tensor is fixed at tracing time. Grouped summation
preserves physical dimensionality and rejects absolute readings.
Ordinary sums are unchanged; traced equations execute outside the
preview context. Runtime topology and general inverse network solving
are not part of this increment.

## Explicit coordinate bindings

Bind coordinate axes independently of mathematical inputs using the optional
`axes=` keyword on system construction. Enable the preview when creating
the instance; subsequent evaluations do not require the context.

```python exec="off"
from bilt import axis, coordinate_axis, preview, tensor

site = axis("site")
# Given a Selection system with a values field over site:
with preview("coordinate_connectivity"):
    model = Selection(
        values=tensor([2.0, 5.0], over=site),
        axes=(coordinate_axis(site, ("reference", "other")),),
    )
```

Bindings are snapshotted at construction and participate in the evaluation's
coordinate order and compilation cache. Construct a new instance to change
its grid. Input extents and labels must agree with the explicit bindings.
These axes are not mathematical ports; an existing port named `axes`
retains its original meaning and cannot use the preview constructor keyword.

Explicitly bound axes also supply extents to supported coupled linear blocks
whose domain hints require them, without dummy input tensors.
The runtime keyword is not yet described by dataclass-transform static
constructor signatures; this is a typing limitation before graduation.
Independent nested-system axis scopes and runtime topology remain unsupported.

## Shared connectivity semantics

For the same captured reference tensor, selection and grouped summation
represent a gather and its transpose. Bilt internally shares an immutable
symbolic descriptor and resolves forward indices and reverse adjacency
once per evaluation. Structural dependency tracing and numerical lowering
use the same resolution, including coordinate label alignment. Repeated
references accumulate in the transpose and unused coordinates contribute
zero. Neither operation requires constructing a dense incidence matrix.

The existing preview APIs are unchanged. This does not introduce public
operator algebra, runtime topology, general inverse solving or conservation
proofs.

## Relative coordinate references

For an ordered discretisation, the same relationship often applies at
every resolution. Use `coordinate_offset` with existing selection and
grouped summation. Enable `coordinate_connectivity` when tracing equations.

```python exec="off"
from bilt import Tensor, axis, coordinate_offset, equation, preview

cell = axis("cell")
face = axis("face")
upstream = coordinate_offset(cell)
downstream = coordinate_offset(cell, offset=1)

with preview("coordinate_connectivity"):

    @equation
    def mass_balance(mass_flow: Tensor) -> bool:
        return mass_flow.sel(face, upstream) == mass_flow.sel(face, downstream)

    @equation
    def scatter(cell_flow: Tensor, face_flow: Tensor) -> bool:
        return face_flow == cell_flow.sum(cell, group_by=downstream, into=face)
```

A relative reference specifies position `i + offset` on the referenced
axis for each position `i` of the reference axis, irrespective of the
coordinate labels. Both concrete axes must be bound when evaluating,
for example using the explicit constructor bindings above. Invalid offsets
are rejected rather than wrapped or clipped. Descriptors are immutable,
constant-size metadata; the shared gather/transpose machinery resolves
linear-size indices and reverse adjacency at evaluation, not dense matrices.
Same-axis shifts, partial mappings, periodic boundaries, arbitrary
coordinate arithmetic and sparse inverse solves remain unsupported.

## Partial tensor construction

Explicitly opt in to a partial coordinate mapping using `partial=True`.
This constructs a `PartialTensor`, not an ordinary numerical tensor.

```python exec="on" source="above"
from bilt import axis, coordinate_axis, preview, tensor

node = axis("node")
grid = coordinate_axis(node, range(5))
with preview("coordinate_connectivity"):
    displacement = tensor({0: 0.0, 4: 0.0}, over=node, partial=True)

assert displacement.resolve(grid) == ((0, 0.0), (4, 0.0))
```

Only supplied labels and real finite scalar magnitudes are stored; missing
coordinates are not assigned zeros or NaNs. An optional `unit=` labels the
prescribed magnitudes. The full coordinate space is provided separately.
`resolve` validates the labels against a concrete axis and returns immutable
(position, value) pairs in its order; positions are zero-based and omitted
positions remain unspecified. Duplicate axis labels and labels outside the
axis are rejected. Empty and complete partial mappings are permitted.
Ordinary mappings retain their complete-tensor semantics.

Partial tensors can be supplied as system inputs with a bound full axis.
Enable the preview at construction. Flat equality systems use coordinate
planning when a requested port is not fully supplied. Explicit equation
`Annotated[..., domain(...)]` hints are required for other unknown ports;
no general domain inference is performed. Partial values are not exposed
as completed system properties. The ordinary whole-port planner is unchanged.

Inspect the structural route with `implementation.coordinate_plan(inputs,
output, axes=...)`. The cached route depends on domains, axis bindings,
and prescribed coordinate positions, not their numeric values. Structural
matching alone does not establish numerical rank or consistency. The bounded
linear execution path uses exact symbolic linear coefficients, substitutes
prescribed magnitudes in coherent units, solves the selected coordinate
route with the active Python or JAX backend, and returns complete tensors.
Known-only residuals and solved rows are checked for consistency. Dense
assembly is limited to 2048 scalar columns and rows before selection; the
initial implementation supports scalar and one-axis layouts only. Assembly
and validation are host-side; this path is not end-to-end JIT compiled.
Transforms, nested systems, unresolved automatic gradients, nonlinear unknowns,
and sparse execution remain unsupported.


## Integrated spatial example

The engineering examples workspace includes an energy-derived fixed-end
elastic rod (`packages/examples/src/examples/elastic_rod.py`). The same
three equations apply at all resolutions: relative gather for extension,
local `grad` of quadratic elastic energy for force, and grouped summation
for nodal equilibrium. Partial inputs prescribe the endpoint displacements
and interior loads; the incidence planner discovers the unknown coordinates
and the existing linear backend solves them.

The accompanying tests compare the result with the analytical displacement,
element force, reactions and global force balance at 4, 16 and 64 elements
on Python and JAX. This is a bounded demonstration of coordinate connectivity,
not a general PDE or finite-element solver.

See the [verified elastic rod worked example](verified-elastic-rod.md) for the
local constitutive proofs, deliberate mistakes and numerical validation.
