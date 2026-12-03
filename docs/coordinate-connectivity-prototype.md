# Coordinate connectivity through ordinary equations (experimental)

Related: #430, #520, #602. This is a deliberately isolated prototype, not a new
public connectivity API. The test module contains runnable examples. The
principle is one way to declare physical relationships: ordinary equations.

| Use case | Modelling relationship | Reference lowering |
| --- | --- | --- |
| Electrolysis | Weighted species/reaction contraction | S times extent |
| Three-cell pipe | Relative coordinate mapping, local heat transfer | Selection matrix and contraction |
| Arbitrary resistor network | Named endpoint references, node balance | Gather and transpose (grouped sum) |
| Heterogeneous systems | Existing equations between subsystem ports | Qualified equations |

CoordinateMap is test-only, constructed from direct CoordinateAxis inputs,
and validates references. Offset follows the order of the axis, not numerical
coordinate arithmetic. A missing reference has an explicitly zero row in the
reference matrix; the pipe adds an inlet contribution at that row. It is not
a general policy for out-of-domain selections. Repeated references are legal:
the transpose sums their contributions.

The pipe uses temperatures in K, capacity rate in W/K, and heat in W (plain
numbers to isolate structural behaviour). Its three temperatures are
320, 336, 348.8 K and its heat inputs are 2000, 1600, 1280 W. The heat transfer
and energy balance are equivalent for constant cp, known eta and positive
flow. The circuit uses prescribed potentials; it does not yet solve for
unknown node potentials. Its signed injections sum to zero. Chemistry uses
ordinary weighted contraction and checks H and O conservation.

Run:
```sh
uv run pytest tests/api/test_coordinate_connectivity_prototype.py -q
```

## Intended next experiment

A production implementation should expose this through existing operations
rather than introducing a parallel modelling API:

- Extend sel(axis, ...) to accept an axis-aware coordinate map, including
  regular offsets and literal selectors. Explicitly define output axes,
  repeated references and missing/boundary policies.
- Extend sum(axis, ...) to group by a coordinate map with an explicit target
  axis and zero for empty groups. This is the transpose of gather.
- Treat structural maps as known before planning and preserve their sparsity.
  Regular offsets could be represented in O(1) metadata; arbitrary maps in
  O(E). Do not infer topology from arbitrary runtime zeros.
- Keep ordinary weighted contraction for stoichiometry; it is not a pure
  gather. Keep conservation semantics in the equations.
- Test solving in both directions, partial knowns, nonlinear cell relations,
  orthogonal sweep axes and arbitrary network junctions. Use coordinate-level
  matching and SCC analysis before claiming a scan or sparse solve.
- Direct coordinate-axis evaluation (#520) and scalar field domain association
  still require design; this prototype consumes coordinate axes to construct
  ordinary tensor inputs, not as automatic system port binding.
- Heterogeneous components should continue using qualified equations across
  subsystem boundaries. Test reuse of typed equation groups separately.

Dense reference lowering is O(N^2) for a chain; the map descriptor stores
O(N) references and the large-topology test deliberately does not materialise
a matrix. There is no sparse solver, compiler-generated scan, new selector,
or public API here. No procedural solver fallback is used.


## Native selector experiment

A fixed map is now represented symbolically as `CoordinateMap(CELL, ("inlet",
"middle", "inlet"))` and used with the existing `temperature.sel(FACE, map)`
operation. It replaces FACE with CELL and preserves other axes. Both axes
must be bound in the evaluation, and the destination axis must not already
be in the receiver. Repeated source references are legal. Missing references
are rejected. The lowering uses a positional gather and axis swap, not a
selection matrix; structural coordinate queries retain the exact mapping.

This first increment deliberately uses static captured maps (not runtime
tensor-valued selectors or regular offset descriptors). The old matrix
examples remain as numerical references. Joint inverse execution can still
use the existing dense linear block machinery; efficient coordinate-level
causalisation, grouped sum, partial boundary conditions and direct axis inputs
remain unimplemented. The tests probe forward selection, dependency semantics and forward/inverse
pipe solving through ordinary equations. Native selection does not imply
sparse joint solving; the existing linear solver may still allocate dense blocks.
