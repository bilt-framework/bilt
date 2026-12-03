# Coordinate connectivity through ordinary equations (experimental)

Related: #430, #520, #602. The principle is one way to declare physical
relationships: ordinary equations. No public map or connector class is needed.

```python
CELL = axis("cell")
FACE = axis("face")
upstream = tensor({"cell_1": "inlet", "cell_2": "junction_1", "cell_3": "junction_2"}, over=CELL)


@equation
def selection(temperature: Tensor, temperature_in: Tensor) -> bool:
    return temperature_in == temperature.sel(FACE, upstream)
```

The tensor's domain defines the result axis, its values define the references,
and the existing sel() axis argument identifies the source. The symbolic
compiler snapshots the captured tensor as immutable coordinate metadata.
The numerical backend resolves labels to positions and performs a gather,
not a matrix multiplication. Repeated references are legal.

This increment supports captured, unitless, one-dimensional selector tensors
with a distinct destination axis. Both axes must be bound during evaluation.
It does not support a selector supplied as a system field yet: runtime
topology needs to be known before planning and included in cache identity.
The full ordinary tensor constructor is unchanged, including NumPy's usual
dtype coercion rules. Direct coordinate-axis evaluation (#520), regular
offset descriptors, general boundary subsets and grouped sum remain open.
Joint inverse execution can still allocate dense linear blocks; this is not
a sparse solver or a compiler-generated scan.

Tests use the native selection API for a three-cell pipe, arbitrary resistor
connections, repeated labels and independent sweep axes. They probe forward
and inverse pipe solving, and a 10,000-coordinate dependency query.
Each engineering model is defined once; independent numerical references
check the expected pipe and circuit results and chemical conservation.
Grouped circuit conservation remains a reference calculation until grouped
sum is implemented.

```sh
uv run pytest tests/api/test_tensors.py tests/api/test_coordinate_selection.py tests/api/test_connectivity.py -q
```


## Named tensor construction

The ordinary tensor constructor also accepts a one-axis mapping. Dictionary
keys are coordinate labels and values remain ordinary tensor data. The first
bound order determines evaluation order; subsequent labelled inputs with the
same labels are reindexed. Conflicting label sets are rejected. Computed
tensors and unit conversion preserve the associated coordinate axes.
Captured selector dictionaries are aligned against the result axis rather
than assumed to have identical insertion order. Unlabelled arrays remain
positional. Nested dictionaries and partial label sets are not supported
by this increment. If no model input supplies the result axis, it must
still be bound explicitly.
