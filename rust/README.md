# Native Bilt compiler development

This is the contributor-facing migration contract, not a description of a
new public API. The tracking issue is [#63](https://github.com/bilt-framework/bilt/issues/63);
symbolic atoms are tracked by [#96](https://github.com/bilt-framework/bilt/issues/96).
PR 2 introduces the native immutable symbolic DAG and an explicit bulk
import boundary; PR 3 implements its first native operations: identity-based
traversal, occurrence counts and batched syntactic symbol dependencies.
PR 4 establishes the first optional integration at coupled-block affine
extraction. PR 5 implements native affine form construction, PR 6 reuses
forests across passes, and PR 7 extends the same boundary to linear
tensor-operator classification. PR 8 retires the Python tensor-operator
validator in favour of that native pass for both affine strategies. PR 9
returns structured affine diagnostics and selects native block classification
by default. PR 10 reuses the same affine forms and arithmetic builder to
isolate repeated scalar targets. PR 11 extends the same builder and
export boundary to single-occurrence inverse rules. PR 12 consolidates
request-local graph ownership across scalar isolation and block passes. PR 13
consolidates scalar isolation into one raw-relation query. PR 14 introduces
a shared native dependency planner for settled local and qualified assignments.
PR 15 introduces shared native local incidence ownership and scope queries.
PR 16 retires Python structural decomposition and its graph-copy preflight.
PR 17 moves weighted execution candidate graphs and matching into Rust.
PR 22 moves request-local dependency settlement into Rust and keeps child-route
queries in Python through a resumable native interface.
PR 23 moves qualified structural expansion state into Rust while Python
continues to inspect child models and map original source identities.
PR 24 shares the finalized qualified incidence between structural validation
and expanded execution matching.
PR 25 proves target coupling from that same finalized incidence and reuses
each proof for local and qualified support checks.
PR 28 carries ordinary matching candidates through settlement and block
ordering using the native model's attribute and source-row IDs.
PR 29 feeds cached local incidence scopes directly into qualified expansion.
Public model construction/evaluation APIs remain unchanged.

## Compiler boundary

Python remains responsible for model authoring, decorator/signature/source
inspection, public quantities and tensors, runtime contexts, backend
adapters and the numerical libraries. Rust should progressively own the
compiler's immutable mathematical data, structural search, mathematical
transformations and backend-independent lowering.

The intended boundary is a model representation entering the compiler and
a checked computational representation leaving it. Do not create a second
public modelling API or assume ordinary Python transforms can all be
converted into native operations. Unsupported transforms remain explicit
external operations with Python-owned handles. Preserve hierarchy and
original supplied-input boundaries rather than flattening indiscriminately.

The production compiler must be able to reconsider a candidate when
isolation, domain validation, coupled-block classification or backend
capabilities reject it. Preserve the distinction between structural
determinacy, mathematical realisability and numerical solvability. See
[#91](https://github.com/bilt-framework/bilt/issues/91),
[#153](https://github.com/bilt-framework/bilt/issues/153) and
[#491](https://github.com/bilt-framework/bilt/issues/491).

## Native implementation conventions

- Use the existing Cargo workspace and `bilt._native` extension. Keep PyO3
  conversion and exception translation at the boundary; new compiler
  algorithms and data structures should be ordinary Rust code which can
  be tested without a Python interpreter. Split into further crates only
  when a demonstrated dependency or ownership boundary calls for it.
- Migrate coherent operations, not isolated attribute accesses. Prefer
  interned identifiers and owned or shared immutable data inside the
  compiler. Batch conversions where possible; do not repeatedly call back
  into Python to inspect each expression or graph node.
- Preserve the semantics of the existing symbolic API, including custom
  atom-type identity, hash-consing, object identity while interned objects
  are live, weak-cache lifetimes, immutability, arbitrary-precision Python
  integers, and supported coordinate, axis and quantity payloads. Do not
  redefine structural equality or numeric semantics as a consequence of
  the port. Decide representation details in the relevant implementation
  PR and test them at the Python boundary.
- Preserve equation/port identity, qualified instance paths, axis ordering,
  physical dimensions, absolute/relative quantities and diagnostic
  attribution. A dimension is not a named tensor domain.
- Use typed results for fallible operations. Map errors to the existing
  Python exception classes and retain sufficient context for route
  rejection and diagnostic chains; normal unsupported operations must
  not panic or silently change the calculation.
- Keep the native interface private and typed in `src/bilt/_native.pyi`.
  Keep Python-facing wrappers compatible and avoid exposing native
  storage details to model code.
- Make iteration and scheduling deterministic where the existing
  contract requires ordering. Do not let hash-table iteration or numeric
  identifiers silently alter matching preferences or selected routes.
- Keep model definitions, request-local search state, compiled artefacts
  and execution values separate. Do not introduce global ProgramIR
  memoisation or additional caches without measured reuse; #491
  records why the previous request-local IR cache was rejected.
- Keep the existing numerical solvers and Python/JAX backends during
  migration. A new solver, matching algorithm or optimisation pass is
  a separate change with its own mathematical and performance evidence.

## Symbolic graph representation

The native symbolic module distinguishes atom IDs from expression IDs.
An expression is an atom head and an ordered list of child expression
IDs. IDs are local to one imported forest, not stable source names or
memory addresses. Nodes are stored in child-before-parent order; repeated
child/root references preserve sharing and multiplicity without recursion.

`NativeExpressionGraph.from_trees()` builds a single request-owned snapshot
from already hash-consed Python trees, and crosses PyO3 once for the
whole forest. The native graph independently validates its references
and stores no Python objects. The Python sidecar retains original atom
and expression objects, preserving custom atom-type identity, provenance
and opaque payloads. Its lifetime is the lifetime of the imported graph,
not a global cache.

Native atoms represent canonical operator identities, symbols, integer
and axis-index values (lossless hexadecimal, not a fixed-width integer)
and IEEE binary64 bit patterns. Domains, coordinates and quantities
currently retain their source identity as typed opaque metadata; arbitrary
hashable atoms are opaque rather than being coerced. Equal payloads
do not imply equal imported atom identities. The import intentionally
does not re-intern already interned source nodes: even distinct live
objects after a cache reset remain distinct.

This is the starting representation for native operations, not a public
serialisation format. Symbolic constructors and weak interning remain
in Python for now. The subsequent migration should operate on the
imported native graph directly, adding native construction/interning
for transformed expressions as required and measuring the whole
transfer-plus-operation cost before switching callers. Avoid adding
a Rust handle to every Python expression constructor just to maintain
a duplicate graph that the current Python passes do not yet use.

## Native symbolic analysis

The private graph interface now supports unique reachable subtrees and
identity-based containment for any imported expression ID, and batched
symbol dependencies and occurrence counts in original root order. Symbol
dependencies are syntactic: they include symbols anywhere in an expression
(including predicates), not coordinate-specific incidence, numerical
sensitivity or proof of mathematical dependence. Native symbol identities
are distinct from symbol names. The Python sidecar translates the IDs to
the original names, including symbol payloads that cannot be encoded as
Rust strings (marked as opaque symbols rather than general opaque atoms).

Occurrence counts use child-before-parent dynamic programming across the
forest, preserving repeated edges. They use checked 64-bit arithmetic;
an overflowing result is explicitly absent, not rounded or saturated.
The Python bridge recomputes exact counts using the retained source
topology in that rare case. It does not expand the expression tree or
perform per-node FFI calls. A target absent from the imported forest has
zero occurrences in every root.

The new operations are available on request-owned imported graphs.
Existing Python callers remain authoritative until the compiler can
reuse a forest across multiple passes and the full transfer-inclusive
comparison supports switching the caller. Do not import a fresh graph
inside each individual invocation of the existing Python traversal
helpers. The checked benchmarks compare the Python path, native queries
on an existing forest and the same native queries including the import.

## First compiler integration: coupled-block affine extraction

The initial ownership seam is the symbolic realisation of a selected
primitive equation block, not an individual symbolic helper and not the
entire unexpanded model. The internal block input in
`core/_structural_analysis/_linear_block.py` normalises both local
`PlanBlock` and expanded `QualifiedBlock` into ordered validated equality
rows and an explicit set of unknowns. Local rows retain sorted matched
output order; qualified rows and columns retain caller order. The original
block and its row source objects remain authoritative for identity,
instance paths, declared ports, domain hints and diagnostics.

The default native block classifier imports the whole validated forest once,
including canonical arithmetic atoms and constants. A topological pass
computes syntactic leaf dependencies and sparse affine forms. Rust
constructs coefficients and RHS using the same limited expression
simplification rules as Python, with an append-only, pass-local
interner. It transfers only reachable generated nodes and ordered row
references back to Python; original atom/tree identities are retained.
No numeric folding, tensor layout, rank analysis or backend policy is
introduced.

The unified native classifier distinguishes a definite affine rejection
from an indeterminate construction (nonstandard payloads, malformed
expressions or excessive simplification depth/expansion). After a definite
affine rejection it checks supported linear tensor operators using the same
dependency mask, including reductions and literal selections. Tensor rows
retain the complete source expressions, not constructed coefficients.
Per-row rejection information identifies the offending source subtree;
Python attaches the current equation name and instance path. Nonlinear
residual extraction and all domain and numerical lowering remain in Python.

Tensor-operator validation now always uses the native pass, including
coordinate-constrained execution. The old recursive Python validator exists
only as an independent differential-test oracle. The standalone native
query validates a batch of source equations without speculative affine
construction, retaining opaque symbol and integer identities at the boundary.
Only indeterminate affine results request Python replay. Strict affine-only
callers translate native nonlinear and unsupported-expression verdicts from
the original offending subtree, preserving the cause and row label. Native
runtime errors propagate rather than being misclassified as nonlinearity. If a
later row is malformed, the strict entry point analyses the valid prefix to
preserve the original lazy error order.

### Scalar isolation

The native equation forest receives the raw binary relation and target once.
Rust checks the original conditional/masked guard, normalises both sides,
and counts target occurrences up to two across shared DAG nodes. It selects
orientation and inverse rules for a single occurrence, or constructs the
difference of affine forms for repeated symbolic targets using the same
arithmetic and coefficient extraction as coupled blocks. Generated normalised
nodes stay in the builder rather than requiring another forest import.

The single query returns the normalised RHS, a definite rejection (including
the exact offending intermediate expression where applicable), or an
indeterminate result requesting reference replay. Python preserves the
relation head and target identities, formats existing exceptions, and
bypasses import for a symbolic leaf already isolated on one side when absent
from the other. No additional inverse operators or numeric folding are
introduced.

The former Python dispatch, separate inverse/affine bridges and staging
dataclasses are retired. Independent Python inverse and affine arithmetic
remain for differential tests, resource limits, unsupported custom payloads,
and compound targets absent from the imported graph that simplification may
create. These exceptional paths do not change the default strategy.

### Request-scoped compiler ownership

The causalization analyser establishes a private `symbolic_compiler_scope()`
at analysis, joint analysis and standalone route-query entry points.
Nested analyses share the same native-default session for the entire request,
including preflight, matching, planning and realisation. An explicit private
`symbolic_compiler_scope(native_affine=False)` selects the legacy reference
affine strategy only for comparative tests and benchmarks. No individual block compiler or realiser selects its own
strategy.

The symbolic layer owns one bounded forest cache for scalar isolation,
strict affine extraction and tensor/operator classification. On an exact
root-set hit the original graph is reused; on an overlapping root-set miss
the session selects the cached forest with the largest source-row overlap
(smallest graph on ties). Native projection compacts the shared roots and
returns identity maps for the Python sidecar. Extending a compact prefix
copies its native tables, visits only previously unseen Python nodes and
transfers only new atoms and node rows. The source is never mutated.
This avoids importing existing symbolic identities again, but is not yet
a shared append-only native arena; disjoint root sets and nodes absent
from the selected prefix still require import. Scalar calls outside a
compiler request remain uncached.

An immutable native graph can be queried with different unknown columns.
The session also retains completed classifications and standalone tensor
verdicts for the same ordered columns. Both block strategies reuse the
same forest cache.
Reordered rows and repeated identical trees are projected back into the
caller's exact order and multiplicity, including per-row diagnostics.
Each classification validates the original source rows and constructs a
`LinearBlock` or `LinearOperatorBlock` with the caller's block identity.
Indeterminate classifications still request reference replay, not a cached
exception or a claim of nonlinearity.

Forest and result retention are bounded and request-local. No numerical
domains, backend callables, route failures or instance values are retained.
Route-cache invalidation therefore does not invalidate symbolic results.
Compact forests may still duplicate native storage and sidecar references
within the bounded cache. A shared append-only request arena, with stable
IDs across all source and generated expressions, is a later architectural
step if profiling justifies it.

Measure single extraction, repeated extraction (with and without graph
reuse), complete cold analysis and warm evaluation. Native affine construction
is the default, subject to paired CI performance review. Native tensor
validation is authoritative in both strategies.
Keep Python affine arithmetic for indeterminate replay and reference checks;
remove it incrementally as exceptional cases acquire equivalent native
implementations.

## Native dependency planning

Candidate matching and retry policy remain Python orchestration around native
matching. The native settlement state machine owns request-local dependency
traversal and child-boundary policy; Python resolves recursive child routes and
validates mathematical structure through resumable requests. Local matching
converts graph endpoints to immutable model source IDs and dense attribute
ranks once per candidate. The ranks follow lexical name order and are reused
by settlement and block planning. The expanded planner passes an indexed
table into the same block-planning algorithm.

Each settlement keeps the latest child-route answer for each output and
policy, including unsuccessful answers. Preferred and speculative boundaries
are fixed by the candidate. Established and incremental queries use the
growing set of established inputs, so its size identifies the current
boundary. A cached success still traverses the returned dependencies and
counts against the same resolution budget. Starting a new settlement discards
these answers, including when retrying the same matching after a failure.

Rust selects the dependency closure, terminating at supplied attributes
even if a candidate producer exists for them. It returns the first missing
producer in the caller's original stack traversal order, or iterative SCC
decomposition followed by a deterministic producer-before-consumer block
schedule. A singleton self-loop is cyclic; member order and ready-block
ties are lexical by output, and duplicate dependency edges never change
the schedule. No native graph or plan is cached across requests.

The former Python dependency graph and SCC condensation helpers are
removed from production. A rustworkx-based reference is retained only
in benchmarks and differential tests. Python still owns source/instance
identity, resolves child routes through the resumable adapter, classifies
coupled blocks mathematically, and handles backend capabilities and retry
policy. Both planners now validate
coupled blocks in the same producer-first order; if multiple expanded
blocks are unsupported, the first reported rejection may therefore differ
from the former SCC-discovery order. Candidate acceptability is unchanged.

Local block planning consumes the settlement engine's dependency IDs directly
and returns ordered source identifiers. Python decodes only the requested
blocks and maps missing producers back to their names. A successful local
candidate can seed a later target with the same supplied inputs. Its frozen
`NativeLocalMatching` indexes original source rows by output rank in match
order. Both settlement and Python lookups use that same index. Membership
checks read a single rank, and only explicit iteration exports the output
ranks. Python resolves a source object only when a caller requests its value.

For local required-input queries, settlement returns the supplied attribute
IDs consumed by the selected target closure. Speculative child routes can
settle additional producers, so only dependencies of selected blocks count.
Only cyclic blocks cross into Python for mathematical classification. Child
route callbacks exchange port sets directly.

Qualified input queries follow the same rule. The expanded matching graph
contains only unknowns, so Rust reads supplied names from the original
qualified rows selected for the target. Both cyclic and acyclic rows
contribute inputs. Python classifies the cyclic blocks before accepting
the route. Full execution plans still decode all selected blocks.

## Native incidence ownership

Each ordinary implementation has one lazy, backend-independent
`StructuralAnalysis` source collection. Both structural inspection and
all causalization analysers (including nonlinear preview) share its
immutable `FullIncidenceGraph` rather than independently importing the same
constituents. Backend-specific matching, route failures and compiled
artefacts remain analyser/request-local. The independent exhaustive
analyser can iterate the source collection without importing topology.
Input-dependent gradient resolution still creates a graph for the resolved
constituents; different implementations retain independent graph owners.

The native incidence object stores the complete model-level bipartite
topology and row kinds with local node IDs. The Python sidecar retains
original constituent objects and names, including qualified child ports.
One bulk scope query passes supplied and target IDs and returns selected
primitive rows, touched child boundaries (supplied and required ports), and
visible attributes. Supplied attributes terminate traversal; transforms
are visited only from their declared output, and children are never
expanded by this pass. Absent names remain visible at the Python boundary.
Multiple references to a primitive source are deduplicated when constructing
the Python scope, not by merging distinct graph rows.

The old Python structural walk is retired. PR 15 originally retained a
lazy rustworkx matching view with exact interleaved allocation order.
PR 17 replaces it with a request-local native candidate graph. Request-local
scope-result caches are unchanged; no route or numerical data enters the
persistent topology. Qualified expansion state is request-local native state;
Python still orchestrates candidate queries, opens child implementations, and
maps source identities. Each scope retains its owning native topology and
the selected row and port IDs. Expansion qualifies those IDs directly and
deduplicates primitive sources within each instance path. The shared
inspection cache defers construction of Python model objects until a caller
requests an inspection view.

## Native structural decomposition

Finalized qualified expansion indexes unknown attributes and original
primitive rows in Rust. It removes supplied attributes and uses the native
iterative Hopcroft–Karp matcher and alternating-path traversal to classify
under-, well- and overdetermined regions.
Python retains diagnostic names and source/instance identity; the three
returned regions are independent of the particular maximum matching.
Bounded coordinate and local incidence use the same decomposition algorithm.
A completed expansion can provide its snapshot directly for producer hints
without building an inspection graph.
The old expanded rustworkx graph constructor and collection helpers are
removed; internal inspection and benchmark checks now use snapshots and
indexed tables.

The Python DM algorithm and its graph-specific unit cases are retired:
Rust tests cover the graph properties, including all 512 labelled 3×3
bipartite graphs and a long augmenting path. A benchmark-only Python
reference remains for differential parity on sparse, rectangular and
supplied-input graphs. Python tests retain boundary conversion, diagnostics,
non-mutation, and model/solver integration checks.

Execution search lazily builds its weighted matching graph from the
well-determined region of the same qualified topology. Validation counts
all unknown incidences on transform rows, while execution candidates use
only the declared output. Compact candidate IDs preserve attribute order,
source-row order and edge insertion order. Python opens child implementations,
queries cached scopes, maps native source IDs to original objects and
formats diagnostics.

## Native execution candidate matching

The immutable local incidence owner creates a request-local stable graph in
Rust. Transforms retain only their output edge; opaque children create one
candidate per unknown port. Ready primitives receive weight one, unresolved
children and other primitive directions weight zero. A transform that reads
its own output is not treated as ready. Python still selects producer hints
using source and qualified path identity, then applies preferred weight two
in one native call. The full structural incidence and its sidecar remain
immutable. ODE instantaneous validation also uses the local incidence owner
directly, retiring the last legacy local rustworkx view.

Both local and expanded search use the pinned `rustworkx-core` 0.18.1
weighted maximum-cardinality algorithm on its stable graph representation.
The allocation sequence (including reused child node and edge indices)
matches the previous Python rustworkx 0.18.1 graph. No Python weight callback
or graph copy is required by the matcher. The Python sidecar maps the
candidate indices back to the original source objects; branch copies share
that sidecar. Qualified rows transfer an indexed candidate table once. Pure
graph construction, weight and copy tests live in Rust. Python tests cover
mapping behaviour, source identity and retries through the compiler interface.

The new crate dependency reuses the proven matcher rather than introducing
a different weighted algorithm or tie policy. Its extra transitive build
dependencies and wheel size are trade-offs to monitor in CI. The Python
rustworkx package and NetworkX are development dependencies used by tests
and independent benchmark references.

## Native unavoidable coupling proof

The finalized qualified incidence projects its well-determined region for
the requested target. The proof requires a complete, closed square region.
Equation rows supply undirected candidates, and transform
rows supply only their declared output, retaining all unknown dependencies.
Rust reuses the structural Hopcroft–Karp matcher and the settled dependency
planner to require a perfect assignment and identify multi-variable coupled
ancestors of the target. An imperfect assignment is not a proof of coupling.

Rust returns the coupled ancestors in producer-first order with their
qualified output names and original source-row indices. Python maps the
rows back to their source objects and checks local and qualified support
against the same proof. The component attribute and row sets are invariant
across perfect assignments. Execution search and producer hints use their
own matching contracts. Rust covers the proof exhaustively on small graphs,
and Python covers model and classification integration.

Required-input queries try local planning first. After the first coupled
block rejection in a model with children, they validate the expanded scope
once. If the requested output is in the underdetermined region even with all
offered inputs, no local matching can supply it. An underdetermined branch
elsewhere does not rule out the target. An overconstrained scope still permits
local retries because a route may need only a subset of the offered inputs.

For a validated scope, a supported qualified route can supply the inputs
immediately. If the proof is inconclusive or no qualified route succeeds,
the local candidate iterator resumes. A provisional child-boundary probe
still defers to the parent before this check.

## Native coupled producer hints

When ordinary forward inference stalls, Python still tries equation groups
by qualified owner (deepest first, then mixed owners). Each group transfers
its unresolved attribute IDs once. Rust reuses the execution matcher rather
than the structural proof matcher: a particular partial matching can change
which preferences are found. The dependency SCC pass reuses the existing
native graph traversal, retaining unmatched inputs for closure validation.

The native iterator returns one closed component's full ancestor assignment
at a time. Python maps those IDs back to the original equation rows and
tests mathematical support, stopping at the first accepted hint. The
candidate SCC traversal is deterministic and consumer-first; the order of
independent components may differ from the former Python graph library.
These are weights, not structural proofs or restrictions on execution.
Forward propagation now keeps an indexed request-local state in Rust:
ordered sweeps preserve source priority, supplied values are never
reassigned, and directed transforms require every declared input.
When propagation stalls, Python selects owner groups and classifies the
native coupled candidates as before. Accepted outputs resume the same
forward state without re-importing the rows.

Child-boundary projection uses a second indexed query over the chosen
producer assignments. Rust follows dependencies, stops at child ports,
and rejects missing, foreign-owner or cyclic-to-output internal routes.
Python retains qualified names, source rows and the mathematical
classification policy.

## Native execution candidate search

Local and expanded searches share a resumable native iterator over the
existing weighted matching graph. Rust owns pending branches, visited
edge signatures, failed-direction exclusion and producerless-target pruning.
Local search supplies source identity and dependency IDs only when a first
candidate is rejected; it prunes branches to the target route, including
potential producers matched to a different output. Expanded search retains
its broader policy of branching every selected primitive direction.

Python retains realisation, the mutable failure collection, mapping of
failures to original edges, and decoding candidate IDs back to source
objects. New failures retry the current graph before taking other branches.
The original graph is not modified. Benchmark instrumentation counts
yielded native matchings, excluding exhaustion calls; native unit tests
cover pruning, feedback and exhaustive small-graph target-route equivalence.

## Structural planning boundary

The production whole-port planner uses native incidence, scope selection,
structural decomposition, candidate search, settlement and block ordering.
A request can ask Rust for required inputs without realising every operation.
Python opens child implementations, checks mathematical and backend support,
selects retry policy and maps failures to their original equations. Producer
hints affect preference only. A failed hint cannot establish that a target
is underdetermined.

The bounded partial tensor path has a separate input representation. Python
resolves named-axis relations, validates prescribed coordinates and checks
the node budget before expansion. It streams distinct unknown IDs per
residual into `NativeCoordinateIncidence`. Rust enforces the edge budget
while consuming rows. An empty row is a consistency check and retains its
original residual identity, including when every target is prescribed.

For pending targets, Rust classifies the full incidence, rejects targets
outside the well-determined region and uses the execution matcher to assign
residuals. The shared dependency planner selects the requested closure and
orders its blocks. Within a block coordinates sort by name and numeric index.
Ready blocks retain the display-order tie-break of the first member.
Python maps IDs back to coordinates. Numerical singularity and inconsistency
remain execution concerns.

The exhaustive analyser in `benchmarks/exhaustive_reference` is a comparison
fixture. It is outside the wheel and cannot act as a production fallback.
Keep graph invariants in Rust tests, source and diagnostic checks in Python,
and comparisons against independent algorithms in benchmarks. Changes to
hint preparation need separate performance evidence. They are outside the
structural migration acceptance criteria.

See [coordinate planning measurements](../benchmarks/README.md#bounded-coordinate-planning)
for the cold, cached and execution checks. Release acceptance also requires
the normal cross-platform wheel and compatibility checks.

## Incremental acceptance

For each subsystem, establish the interface and invariants, implement a
native path, demonstrate behavioural equivalence, measure the relevant
performance boundaries, and remove redundant Python implementation once
validated. Do not retain two complete compilers indefinitely. Preserve
explicit fallback only for genuinely unsupported operations, and identify
such fallback in tests and diagnostics.

Use Rust unit tests for native operations and the existing Python suites
for compatibility, error/retry behaviour and numerical parity. Benchmark
both the isolated operation and the caller's end-to-end workload. Faster
native kernels alone do not justify a regression caused by conversion costs
or duplicated analysis. Use the existing wheel workflow, Cargo checks and
type checks rather than adding a second build pipeline.

See [the compiler baseline procedure](../benchmarks/README.md#native-compiler-migration-baseline)
for collecting comparable before/after measurements. PR 1 deliberately
adds only measurement coverage and these conventions; representation
changes start with the symbolic engine.
