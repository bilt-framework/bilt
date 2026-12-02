# Wheatstone bridge: connectors versus incidence matrices

This alternative to the connector-based `examples.circuits` bridge uses
the balance mathematics from
[bilt-stoichiometry](https://github.com/bilt-framework/bilt-stoichiometry).
The two examples have identical resistances, voltage source, branch directions
and reference answers. The matrix example lives outside the circuits package
so it can run without importing the unimplemented connector proposals.

## Common mathematics

For chemistry, the species-by-reaction matrix S maps reaction extents to
changes in species flow: delta_n = S xi.

For a resistive circuit, an oriented node-by-branch matrix B maps branch
currents to net outward node currents: injection = B i. A positive entry
marks the start of a branch and a negative entry marks its end. Each column
sums to zero, just as chemical elemental invariants annihilate S.

For the existing bridge (A is the source positive terminal, C is ground):

    node / branch    arm1 arm2 arm3 arm4 G
    A                  1    0    1    0  0
    B                 -1    1    0    0  1
    C                  0   -1    0   -1  0
    D                  0    0   -1    1 -1

The full incidence has rank 3. Prescribing potentials at A and C leaves
the B/D rows as the independent free-node current balances. The full
matrix is kept for reference; its reduced form is supplied to Bilt.

The same incidence matrix also maps node potentials to branch voltage
differences by the transpose contraction. Fixed source voltage contributes
an offset to the branches leaving A.

    injection = B_free i = 0
    branch_voltage = B_free^T potential + source_weights * supply_voltage
    branch_voltage = resistance * current

Here multiplication by resistance is elementwise. The current and
voltage equations are implemented as named-axis tensor reductions in
Bilt, not as a NumPy or SciPy solver.

## Comparison

The connector formulation defines one reusable resistor and declares
the wiring with Connection[Pin]. It expresses topology naturally,
preserves public children and supports heterogeneous components.

The matrix formulation declares the topology as data. The same three
mathematical relations apply to any network of linear resistive
branches with appropriate boundary potentials. It exposes algebraic
structure for conservation, rank and tensor analysis. It is particularly
useful for many homogeneous components and scenario sweeps, though
this example tests a single operating point.

Neither replaces the other. Connectors can potentially compile to
incidence matrices; stoichiometric matrices describe transformations
within connected components. Circuit incidence matrices are a special
case of signed balance matrices, not chemical reactions.

## Acceptance tests

Both formulations use 10 V, arms 100/200/150/250 ohm and a 50 ohm
galvanometer. Their analytical references are B = 660/101 V,
D = 650/101 V, galvanometer current = 1/505 A and source current =
-59/1010 A (passive sign). The bridge balances at arm4 = 300 ohm.

The forward matrix tests are ordinary tests, not expected failures.
The inverse request uses the proposed ContinuousUnknown because the
unknown resistance times unknown current gives a potentially nonlinear
coupled block. Its strict expected failure is only for the proposal
stub, not an arbitrary solver exception. There is no hidden fallback.

This example intentionally uses a fixed ordered topology, not a new
general-purpose network API. The full matrix is reduced explicitly
rather than claiming automatic handling of redundant constraints.
