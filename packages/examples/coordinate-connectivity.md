# Coordinate connectivity through ordinary equations (experimental)

Related: #430, #520, #602. The principle is one way to declare physical
relationships: ordinary equations. No public map or connector class is needed.

```python exec="off"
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
offset descriptors, general boundary subsets remain open.
Joint inverse execution can still allocate dense linear blocks; this is not
a sparse solver or a compiler-generated scan.

Tests use the native selection API for a three-cell pipe, arbitrary resistor
connections, repeated labels and independent sweep axes. They probe forward
and inverse pipe solving, and a 10,000-coordinate dependency query.
Each engineering model is defined once; independent numerical references
check the expected pipe and circuit results and chemical conservation.
The Wheatstone bridge now probes grouped current balance and unknown node potentials.

```sh
uv run pytest packages/examples/tests/test_pipe_network.py packages/examples/tests/test_wheatstone_bridge.py packages/examples/tests/test_stoichiometry.py -q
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


## Grouped summation

```python exec="off"
@equation
def current_balance(injection: Tensor, current: Tensor) -> bool:
    return injection == (current.sum(BRANCH, group_by=start, into=NODE) - current.sum(BRANCH, group_by=end, into=NODE))
```

Group references use the same captured named tensors as selection. The
destination domain must be bound; unreferenced nodes receive zero. The
numerical operator is scatter-add, the transpose of gather. The coupled
linear solver still uses a dense basis; this does not establish sparse
inverse execution.

## Inverse Wheatstone bridge

Use a scalar adjustable resistance and expose its voltage and current
as ordinary equation ports. The fixed-resistance tensor has a zero at
the adjustable branch; the adjustable mask inserts that branch's voltage.
Ohm's law relates its voltage, current and resistance. Specify either the
adjustable resistance or the galvanometer current, not both. This permits
a linear coupled network calculation followed by scalar isolation of
the resistance when the bridge is balanced. It is not a general nonlinear
solver or a partially specified tensor feature. No balancing formula is
used in the model. The acceptance test requests 300 ohms from zero
galvanometer current, with the same topology and equations as the forward
problem. Forward tests and inverse pipe tests are retained. Inverse bridge routing is currently rejected by the structural analyser: a single selected current cannot yet be isolated as an entire branch tensor. The inverse acceptance test remains an ordinary failing test until this is solved.

## Basic combustor

The chemistry example represents complete methane and hydrogen oxidation,
with independently prescribed fuel conversions. Each reaction term is
declared once as a named (reaction, species, signed coefficient) entry.
The extent is gathered by reaction, multiplied by its signed coefficient,
then grouped onto species. No dense stoichiometric matrix is necessary.

```python exec="off"
changes == (coefficients * extent.sel(REACTION, TERM_REACTION)).sum(TERM, group_by=TERM_SPECIES, into=SPECIES)
outlet == inlet + changes
```

The model also sums lower-heating-value reaction heat and solves a simple
steady-state adiabatic sensible-enthalpy balance. Acceptance tests use
methane, a methane/hydrogen blend, and partial conversion, with independent
carbon, hydrogen, oxygen and nitrogen conservation checks. Nitrogen is
inert; the oxygen feed must be sufficient for the specified conversions.
The fixed heat capacities are illustrative: no equilibrium, dissociation,
kinetics, heat loss or oxygen-limited conversion is modelled. Temperature
is a first-order estimate, not a design-grade flame temperature.
