# Tensor API

Import tensor helpers from `bilt`. See [Axes, domains and tensors](../guide/dimensions-domains-and-tensors.md)
for an introduction, [Units API](units.md) for physical units, and
[Quantity annotations and typing](quantity-annotations.md) for choosing between `Quantity`, `QuantityTensor`, `Number` and `Tensor`.

## Construction and inspection

| API | Meaning |
| --- | --- |
| `axis(name)` / `Axis(name)` | Named array axis. Axes compare by name; use different names for independent axes. |
| `domain(*axes)` / `Domain(axes=())` | Ordered domain with no repeated axes. |
| `domain()` / `Domain.scalar()` | Empty domain for scalar values. |
| `as_domain(value)` | Convert an `Axis` or iterable of axes to a domain; return an existing domain unchanged. |
| `tensor(values, *, over=None, domain=None, unit=None)` | Construct a tensor from array-like data. Supply either `over` or `domain` for non-scalar data. |
| `tensor(value)` / `tensor(value, unit=unit)` | Rank-zero tensor. |
| `t.values`, `t.shape`, `t.ndim` | NumPy array, shape and rank. |
| `t.domain`, `t.domain.axes`, `t.domain.is_scalar` | Domain, ordered axes and scalar-domain flag. |
| `t.unit` | Physical unit of a `QuantityTensor`. |
| `axis.name` | Axis name. |

```python exec="on" session="tensor-api" source="above"
from bilt import axis, domain, tensor

time = axis("time")
values = tensor([1.0, 3.0, 5.0], over=time)
assert values.domain == domain(time)
assert values.shape == (3,)
```

Array rank must match the number of axes. During evaluation, shared
axes must have equal lengths. Missing axes broadcast; shared ones
align by name. Result axes follow the evaluation's axis binding order.

## Units

| API | Meaning |
| --- | --- |
| `tensor(values, over=time, unit=meter)` | Label the numerical values with a unit. |
| `t.convert_to(unit)` | Rescale values to a compatible unit, retaining the domain. |
| `t * unit` | Label an unlabelled tensor or compose its unit; values are unchanged. |
| `unit * t`, `t / unit` | Compose units on an already labelled tensor. |

Use `Annotated[QuantityTensor, LENGTH]` for tensor-only unit-bearing fields or equation parameters, and `Annotated[Quantity, LENGTH]` for a quantity of any shape. `Tensor` and `Number` ports are outside the physical unit system, so `Annotated[Tensor, LENGTH]` is refused. With a non-optional
unit, `tensor(..., unit=...)` returns `QuantityTensor`; without one it returns
`Tensor`. Computed declared
quantities use coherent units; convert returned tensors for display.

## Reductions

Use these methods in decorated relationships. Each takes one named axis
present in the operand's domain and removes it from the result's domain.

| Method | Result |
| --- | --- |
| `x.mean(axis)` | Arithmetic mean. |
| `x.sum(axis)` | Sum. |
| `x.min(axis)` | Minimum. |
| `x.max(axis)` | Maximum. |
| `x.prod(axis)` | Product. |

In unit-aware equations, mean/sum/min/max retain dimensionality and tags.
`prod` requires a dimensionless operand; `sum` refuses absolute readings.
Reducing the last axis gives a scalar domain. Outputs declared
`QuantityTensor` remain rank-zero tensors; other scalar-domain outputs are numerical
scalars or declared quantities.

**Transforms:** use a single return statement, applying reductions directly to
named parameters with an axis captured by a global or closure name:

```python exec="off"
from bilt import Tensor, transform


@transform
def averaged(values: Tensor) -> Tensor:
    return values.mean(time) * 2.0
```

## Indexing

Use selection in **equations**; `.isel()` and `.sel()` are not lowered in transforms.
Both select one element along an axis and remove that axis from the result.

| Method | Selector |
| --- | --- |
| `x.isel(axis, index)` | Zero-based integer position or symbolic scalar integer expression. Valid negative positions count from the end. |
| `x.sel(axis, coordinate)` | Literal coordinate, including a captured Python constant, on a bound coordinate axis (binding is not exposed by the public API). |

`isel` delegates bounds handling to the backend; invalid-index behaviour may differ.
`sel` requires a matching label. Coordinates may be strings, integers, floats,
`datetime.date` or `datetime.datetime`; float matches allow rounding tolerance.

### Coordinate axes

| API | Meaning |
| --- | --- |
| `coordinate_axis(axis, coordinates)` | Associate iterable coordinate labels with a named axis. |
| `CoordinateAxis(axis, coordinates)` | Direct constructor with a coordinate tuple. |
| `coordinates.axis`, `coordinates.coordinates`, `len(coordinates)` | Axis, labels and length. |

Creating a coordinate axis alone does not bind it to a model evaluation.
Without the coordinate connectivity preview, use `isel` with a position
resolved from the coordinate labels instead:

```python exec="on" session="tensor-api" source="above"
from bilt import coordinate_axis

years = coordinate_axis(time, (2024, 2025, 2026))
position = years.coordinates.index(2025)
assert position == 1
```

Use that captured position in an equation, e.g. `x.isel(time, position)`.
Keep the coordinate order consistent with the input tensor. See the
[worked positional selection](../guide/dimensions-domains-and-tensors.md#select-by-position)
example.

### Coordinate connectivity (preview)

Enable `preview("coordinate_connectivity")` when creating mapping-based
tensors or tracing equations using tensor-valued selectors or grouped sums.
An ordinary positional tensor, scalar selector or ungrouped reduction does
not require opt-in. Already constructed labelled tensors and traced equations
can be evaluated outside the preview context.

```python exec="off"
from bilt import Tensor, axis, equation, preview, tensor

node = axis("node")
edge = axis("edge")

with preview("coordinate_connectivity"):
    potentials = tensor({"left": 2.0, "right": 3.0}, over=node)
    source = tensor({"e0": "left"}, over=edge)

    @equation
    def gather(potential: Tensor, selected: Tensor) -> bool:
        return selected == potential.sel(node, source)

    @equation
    def scatter(flow: Tensor, total: Tensor) -> bool:
        return total == flow.sum(edge, group_by=source, into=node)
```

Mapping construction supports one axis with scalar values and literal
coordinate labels. The labels are available as `t.coordinate_axes` and are
retained through unit conversion. Shared labelled input axes align by
coordinate label; complete compatible label sets are required.

A captured one-axis reference tensor selects a source label for each result
coordinate. Grouped summation reduces the reference axis into a distinct
destination axis, summing contributions with the same destination label.
The destination coordinate set must be established before evaluation.
Empty groups contribute zero. Grouped sums of absolute readings are rejected.

This preview supports fixed captured topology only. It does not expose
partially prescribed tensor coordinates, runtime topology, relative offsets,
or general inverse network solving. Gather and grouped sum are equation
operations, not concrete tensor methods or transform operations.

### Intermediate values

Selection works on **named intermediate ports over known axes**.
Axes, extents and coordinate axes must be established before calculation;
Bilt cannot infer new axes or changed extents on the fly.

Supported tensor arithmetic and reduction/selection expressions retain tensor
methods in equations, so composed receivers such as `(weights*x+y).sum(time)`
can be written directly. Broadcast alignment applies before the reduction.

Subsystem port expressions such as `child.x` still do not expose tensor methods
directly. A child-local equation can reduce its own Tensor parameter, or a parent
can expose the port through a Tensor alias:

```python exec="off"
from bilt import Tensor, equation


@equation
def expose(x: Tensor, child: Child) -> bool:
    return x == child.x


@equation
def aggregate(total: float, x: Tensor) -> bool:
    return total == x.sum(time)
```

Here, `child: Child` identifies a subsystem parameter, while the parent’s
`x: Tensor` provides an alias on which `.sum(time)` can be used.
`time` is defined earlier in the document.

Concrete tensor methods are
model-only: calling them directly on a returned `Tensor` raises `TypeError`.
Outside models, work with `t.values` for numerical operations.

## Conditional selection in equations

Equations can use ordinary `if/elif/else` to select values using scalar or
tensor comparisons. When the predicate varies over a named axis, Bilt
selects elementwise and broadcasts the predicate and branches by axis name.

```python exec="off"
from bilt import equation


@equation
def within_range(x: float, result: float) -> bool:
    if (x > 0) & (x < 5):
        selected = x
    else:
        selected = 0.0
    return result == selected
```

The same equation works with a scalar or tensor `x`. Combine symbolic comparisons
with `&` (and), `|` (or), and `~` (not). **Parenthesise each comparison**:
Python's bitwise precedence differs from comparison precedence. Python's
`and`, `or`, `not` and chained comparisons are not supported for symbolic
predicates.

A scalar predicate with branches on the same domain remains lazy, using Python
branching or JAX `lax.cond`. A tensor predicate, or a scalar predicate selecting
branches with different domains, lowers to internal elementwise selection
(`numpy.where` / `jax.numpy.where`). **Both branches are evaluated** in that
case, even where only one contributes to the result. Avoid expressions that
fail or produce invalid intermediate values outside the selected region.

The result domain is the union of the predicate and branch domains. Both branches
must have compatible physical dimensionality and absolute/relative quantity
kinds. Selection does not create a smaller or partially known tensor. Inverting
an equation through a conditional is unsupported.

This is equation syntax, **not** a public `bilt.where()` or `Tensor.where()`
API. Selection masks are internal, not independent model ports.

## Errors

Import exceptions from `bilt.errors`.

| Exception | Meaning / remedy |
| --- | --- |
| `BiltTensorDomainError` | Missing domain, rank mismatch, absent reduction/selection axis or non-scalar selector. Check the tensor domain and arguments. |
| `BiltInvalidDomainError` | Repeated axis in a domain. |
| `BiltDomainBindingError` | Conflicting axis sizes/coordinates, unbound axis, missing coordinate axis or missing label. |
| `BiltDomainRegistryLockedError` | New axis or coordinate binding attempted after axis order was fixed. Supply consistent input domains and extents before calculation. |
| `BiltSymbolicLoweringError` | Invalid symbolic selection, such as a non-literal `sel` coordinate. |
| `BiltEquationDimensionalityError` | Incompatible physical dimensions/tags or an invalid unit-aware reduction. |
| `BiltUnitError` / `BiltDimensionalityError` | Missing unit or incompatible conversion. |
| `TypeError` / `AttributeError` | Concrete model-only operation, or tensor method called on a plain symbolic expression. |
| `NotImplementedError` | Concrete tensor arithmetic, or unsupported transform reduction form. Use direct parameter reductions in a single return expression. |
