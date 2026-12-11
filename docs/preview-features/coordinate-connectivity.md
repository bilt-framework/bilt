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
positional selection and reductions remain unchanged. This increment does
not add tensor-valued selectors, grouped sums, relative coordinate offsets
or partial tensor inputs.
