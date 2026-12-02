# Bilt API exploration examples

## Chemical process: reverse water-gas shift

The `examples.chemical` package adapts the
[bilt-stoichiometry RWGS example](https://github.com/bilt-framework/bilt-stoichiometry/tree/main/examples/rwgs)
to the proposed connector API. A tensor-valued material port carries signed
species molar rates, positive into a component. Its junctions conserve
each species independently.

```mermaid
flowchart LR
    fresh --> junction
    junction --> reactor
    reactor --> separator
    separator --> product
    separator --> waste
    separator --> junction
```

The reactor consumes and produces species according to the same
species-by-reaction matrix and extent contraction as bilt-stoichiometry:

    changes = S @ extents
    inlet + outlet + changes = 0
    atom_counts @ S = 0

The coefficients are declared by reaction and species name, rather than
by positions in a matrix:

```python
STOICHIOMETRY = {
    "rwgs": {"CO2": -1, "H2": -1, "CO": +1, "H2O": +1},
    "methanation": {"CO2": -1, "H2": -4, "CH4": +1, "H2O": +2},
}
```

The dense coefficient tensor, elemental counts, molar masses and selector
masks are constructed from the named declarations. Unlisted coefficients
are zero. The existing Bilt tensor API still receives ordered arrays,
so coordinate labels are not retained at runtime.

The separator has no reactions: it partitions its inlet into recycle,
product and waste. The plant connects these components using
`Connection[MaterialPort]`, including own boundary pins and a three-way
feed/recycle junction. Public child fields and context-selected
implementations eliminate pass-through equations.

The reference is the existing 50% conversion, 80% CO selectivity,
50% CO2/H2 recycle, dry H2/CO=2 case. In canonical species order
(CH4, CO, CO2, H2, H2O), fresh flow is (0, 0, 20, 128/3, 0) mol/s,
product (0, 32/3, 0, 64/3, 0), waste (8/3, 0, 20/3, 0, 16).
The connector tests pose both fresh-feed and target-CO-production requests,
and check junction signs and plant-wide conservation.

The reaction-matrix and contraction tests run without proposals.
The integrated plant tests are strict expected failures for
`ProposalNotImplementedError` only, until connectors and child selection
are implemented. No replacement solver is used.

This is a steady-state material-only example. There are no equal
temperature or pressure assumptions at junctions, stream variables,
flow reversal semantics, physical feasibility inequalities or energy
balances. These are deliberately deferred rather than implied by the
flow-only connector. All ports use the same species dimension and fixed
ordering; matching dimension length alone does not establish chemical
identity. The example uses fixed chemistry data, not a new general
reaction declaration API.
