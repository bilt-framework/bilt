# Spatial and network modelling (preview)

Describe connections between components or grid positions using named axes,
rather than manually building connectivity matrices. For example, a rod
element reads displacements at its two endpoints and contributes forces to
those nodes.

Enable `coordinate_connectivity` when constructing coordinate-based inputs
or defining equations using these operations. The
[stable tensor API](../api/tensors.md) is unchanged.

## Label coordinates

A coordinate label identifies a node, cell or other position. Construct a
single-axis tensor from a mapping of labels to values.

```python exec="on" source="above"
from bilt import axis, coordinate_axis, preview, tensor

node = axis("node")
with preview("coordinate_connectivity"):
    values = tensor({"left": 2.0, "right": 3.0}, over=node)

assert values.coordinate_axes == (coordinate_axis(node, ("left", "right")),)
```

Mapping order establishes the initial axis order. Tensors sharing an axis
must have the same full set of labels; Bilt aligns them by label, not array
position. Unlabelled tensors still align by position. Results and unit
conversions preserve labels. Ordinary scalar `sel` selects a labelled position.

## Define the grid

Use `axes=` when the grid must be known independently of supplied values,
for example when some boundary values are unknown.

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

Construct a new instance to change the grid. Input extents and labels must
agree with the bindings, which also participate in the compilation cache.
The keyword is not a model field; an existing field named `axes` takes
precedence. Static constructor typing does not yet advertise this keyword.
Explicit axes also supply sizes to supported coupled linear solves.

## Read values at connected coordinates

A gather reads values on one axis using references on another axis.
For instance, read the displacement at the left node of each element.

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

The reference tensor is fixed when the equation is defined. Each entry names
a source coordinate; repeated references are allowed. Both axes must be bound
and all references must resolve. Other axes are preserved.

## Sum contributions at connected coordinates

Grouped summation collects values from elements at their destination nodes.
For instance, add element force contributions at their left nodes.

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

The references give one destination per source entry. Repeated destinations
accumulate; destinations without contributions receive zero. Other axes and
physical dimensions are preserved; absolute quantities are not supported.
The destination axis must be bound.

Gather and grouped summation with the same references are transpose
operations. Bilt uses the same connectivity for structural analysis and
numerical evaluation without assembling a dense incidence matrix.

## Reuse equations at different resolutions

For ordered grids, use neighbouring positions rather than listing labels.
`coordinate_offset(axis, offset=0)` refers to position `i + offset` on the
referenced axis for every position `i` of the reference axis.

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

By default, `boundary="error"` requires two distinct, explicitly bound
coordinate axes and rejects out-of-range positions. Supply
`boundary="periodic"` to wrap each position modulo the size of the
referenced axis. This uses the established order of the labels, so the
labels need not be numbers. For example, five cells reading three faces
with offset +1 read face positions 1, 2, 0, 1, 2. A grouped sum in the
reverse direction adds the repeated contributions.

## Read neighbours on a periodic grid

A periodic offset can also reference the same axis. A positive offset
reads the next position, so the last cell reads the first.
The output keeps its axes and labels. Same-axis shifts also work on
unlabelled tensors and use the current array size on Python and JAX.
The transpose, `values.sum(x, group_by=east, into=x)`, shifts the
opposite way.

```python exec="off"
east = coordinate_offset(x, offset=1, boundary="periodic")
west = coordinate_offset(x, offset=-1, boundary="periodic")

with preview("coordinate_connectivity"):

    @equation
    def second_difference(u: Tensor, result: Tensor) -> bool:
        return result == u.sel(x, east) - 2 * u + u.sel(x, west)
```

The [heat plate example](https://github.com/bilt-framework/bilt/blob/main/packages/examples/src/examples/periodic_heat.py)
combines two such differences with physical grid spacings. The spacing is
supplied separately for each direction. Put a 1 K temperature perturbation
in a corner and check that heat flows across both periodic edges.

```python exec="on" source="above"
import numpy as np
from examples.periodic_heat import X, Y, HeatPlate, plate

from bilt import tensor
from bilt.units import kelvin, meter, second

initial = np.zeros((3, 5))
initial[0, 0] = 1.0
with plate:
    model = HeatPlate(
        temperature=tensor(initial, over=(Y, X), unit=kelvin),
        dx=2 * meter,
        dy=1 * meter,
        diffusivity=1 * meter**2 / second,
    )
    rate = model.rate.convert_to(kelvin / second).values
    assert rate[0, 0] == -2.5
    assert rate[0, -1] == 0.25
    assert rate[-1, 0] == 1.0
    assert rate.sum() == 0.0
```

This computes the initial rate. A periodic Laplacian cannot uniquely
recover temperature from that rate because adding a constant to every
cell leaves the rate unchanged. Offsets do not introduce a general
inverse stencil solver.

## Prescribe only known boundary values

Use `partial=True` to supply known values without filling missing positions
with zeros or NaNs. Specify the full axis separately.

```python exec="on" source="above"
from bilt import axis, coordinate_axis, preview, tensor

node = axis("node")
grid = coordinate_axis(node, range(5))
with preview("coordinate_connectivity"):
    displacement = tensor({0: 0.0, 4: 0.0}, over=node, partial=True)

assert displacement.resolve(grid) == ((0, 0.0), (4, 0.0))
```

A `PartialTensor` stores finite real magnitudes and distinct labels. An optional
`unit=` specifies their units. Empty and complete mappings are allowed.
`resolve(axis)` returns immutable (zero-based position, value) pairs in axis
order and rejects unknown labels.

In flat systems of equations, Bilt finds a solution plan for missing
coordinates. Supply explicit equation domain hints
(`Annotated[..., domain(...)]`) for other unknown fields. A requested
field is returned as a completed tensor, not a partial input.

Inspect the plan with `implementation.coordinate_plan(inputs, output, axes=...)`.
The plan is cached by domains, labels and known positions, not magnitudes.
Bilt assembles exact symbolic linear coefficients, substitutes known values
in coherent units and solves using the Python or JAX backend. It checks
solved equations and equations containing only known values. Structural
matching alone does not establish numerical rank or consistency.

## Supported cases and limitations

| Capability | Current scope |
| --- | --- |
| Reference topology | Fixed when equations are defined; offsets adapt to grid size |
| Selection and summation | Same-axis shifts for periodic offsets only. Cross-axis mappings require bound coordinates. |
| Partial inputs | Flat linear equality systems, scalar and single-axis layouts |
| Dense assembly | At most 2048 scalar rows and 2048 columns before plan selection |
| Execution | Python and JAX; assembly and checks on the host, not end-to-end JIT |

Runtime topology, nonperiodic same-axis shifts, arbitrary coordinate
arithmetic, partial reference mappings, independently scoped subsystem axes,
transforms, nonlinear partial unknowns, unresolved automatic gradients and
sparse solves are unsupported. General domain inference for partial inputs
is not yet available. Once traced or constructed, preview operations can be
evaluated outside the opt-in context.

See the [energy-based elastic rod](verified-elastic-rod.md) for partial
boundary conditions, an energy-derived force law and numerical validation.
