# Structural search and coupled linear benchmarks

Production evaluation now defaults to the causalization (SCC) analyser. Search
comparisons still explicitly select exhaustive or SCC for each fresh trial,
including nested child evaluations; changing the default does not change the
meaning of the solver labels.

The linear cases exercise the existing optional JAX backend. Use `--all-extras`
to include it; no new dependency group is added.

Run the routine selection:

```sh
uv run --all-extras pytest benchmarks --benchmark-only --timeout=100
```

Run the extended matrix:

```sh
uv run --all-extras pytest benchmarks --search-extended --benchmark-only --timeout=100
```

`--search-large` remains an alias for `--search-extended`. The default is a
small representative selection from every family; extended runs retain every
previously supplied case. Selection changes which cases run, not their models,
timed work, numerical checks or rejection checks. Both modes verify every
round, including `--benchmark-disable` correctness runs. Timeouts still fail.

| Suite | Routine cases | Extended cases |
| --- | ---: | ---: |
| Structural layouts | 30 | 72 |
| Failure recovery | 6 | 18 |
| Scaling and thermal networks | 8 | 25 |
| Difficult requests | 10 | 30 |
| Coupled linear analysis and evaluation | 32 | 96 |
| **Total** | **86** | **241** |

Routine structural cases cover every layout, square/rectangular shape and
acyclic/coupled outcome at depth 1, plus depth-0 links as a primitive baseline.
The depth-2 rectangular coupled siblings case is explicitly retained for both
solvers: it caught the earlier approximately 78-second rejection regression.
SCC now solves the child-owned linear blocks in this fixture; exhaustive still
rejects them. Retain the case to track that successful nested search as well.
Extended structural runs cover the full 72-case product of layouts, shapes,
outcomes, depths 0–2 and solvers.

The existing SCC-only stress endpoints (chain depth 32, tree depth 4 and
parallel depth 3) remain SCC-only in the extended suite. Other existing search workloads are
paired across both solvers. The new coupled linear cases are SCC-only: exhaustive
does not execute these blocks, so a rejection time would not measure equivalent work. No existing case is removed because its timing
resembles another. The largest exhaustive stress combinations are not newly
introduced by this reorganisation.

The structural search benchmarks measure how much work each analyser needs to find a calculation
plan, or establish that no currently supported plan exists. Structural layout
fixtures use scalar inputs `a = 4`, `b = 2` and requested output `x`. They use
acausal equations; the analyser chooses their calculation directions and order.

## What the layouts represent

A **parent** contains a child subsystem and equations connecting its ports to
parent values. The layouts change those parent equations. The examples below
show one parent layer; `inner`, `left` and `right` name child instances.

### Links: connect interfaces without changing their values

```text
inner.a = a
inner.b = b
x = inner.x
```

The parent forwards its inputs to one child and exposes the child's output.
This isolates the cost of crossing subsystem boundaries and following a chain
of nested definitions. With an acyclic child, `x` remains 6 at every depth.

### Arithmetic: calculate values on both sides of a child

```text
inner.a = 2*a + b
inner.b = b + 1
x = inner.x + inner.b
```

The parent calculates the child's inputs, then combines its result with another
boundary value. This exercises dependency ordering across parent and child
calculations. At depth 1, the child receives 10 and 3, produces 13, and the parent
returns `x = 16`.

### Siblings: connect two children through the parent

```text
left.a = a + b
left.b = b
right.a = left.x + a
right.b = b + 1
x = left.x + 2*right.x
```

The right child needs the left child's output before it can calculate its own.
The parent then combines both results. Both children use the same implementation
object, but represent distinct instances with separate values and constraints.
This exercises branching, sibling dependencies and reuse of a child definition.

At depth 1, the left child produces 8, the right child receives 12 and 3 and
produces 15, and the parent returns `x = 38`.

## What depth means

- **Depth 0:** the leaf equations alone, with no child subsystems. All three
  layouts have the same leaf model at this depth.
- **Depth 1:** one parent layer around the leaf model. Links and arithmetic have
  one child; siblings has two.
- **Depth 2:** two parent layers. Links and arithmetic form a chain ending in
  one leaf; siblings forms a tree with four leaves.

For acyclic cases, the expected outputs are calculated independently of the
analysers:

| Layout | Depth 0 | Depth 1 | Depth 2 |
| --- | ---: | ---: | ---: |
| Links | 6 | 6 | 6 |
| Arithmetic | 6 | 16 | 34 |
| Siblings | 6 | 38 | 620 |

## Acyclic and coupled cases

**Acyclic** leaves contain:

```text
x = a + b
y = x + 1
```

These can be ordered as individual calculations. Both solvers must find a plan
and produce the independently calculated `x`; each measured round checks that
numeric result outside the timer.

**Coupled** leaves contain:

```text
x + y = a
x - y = b
```

Neither equation can calculate its output from `a` and `b` alone without also
knowing the other unknown. Together they form a block requiring a simultaneous
solve. SCC solves this linear block at the leaf, including leaves inside nested
or sibling subsystems. Every SCC round checks the independently calculated
numeric answer. The exhaustive solver still rejects these requests because it
requires an acyclic plan; its timings therefore measure a different outcome.

Rejection checks follow explicit exception causes. A failed SCC solve is a
benchmark failure. The exhaustive solver has no dedicated coupled
diagnostic, so it must report an unwrapped no-route error. Its result is recorded
as `no_acyclic_plan`, rather than claiming it diagnosed a coupled block.

## Square and rectangular cases

These labels describe the expanded primitive constraint graph after fixing the
supplied inputs.

- **Square:** the base fixture has equally many equations and unknowns.
- **Rectangular:** add `u + v = x` at every leaf. Each added equation introduces
  two new unknowns, so the graph has more unknowns than equations.

The additional variables are not needed to calculate `x`. Once `x` is known,
there are still many possible pairs of `u` and `v`. The rectangular fixtures
therefore check that surplus underdetermined branches do not invalidate a
determined target or force the analyser to calculate every variable.

For example, the depth-2 sibling model has 23 equations and 23 unknowns in square
form, or 27 equations and 31 unknowns in rectangular form. Its target remains in
the well-determined region in both forms. Equal equation and unknown counts
alone are not a general test of whether a model is solvable.

Expected outcomes are the same in both shapes: acyclic cases succeed, SCC solves
the linear coupled cases, and exhaustive rejects coupled execution. An
underconstraint or overconstraint error is not accepted as a coupled rejection.

The difficult thermal requests also exercise cross-boundary coupling. With both
endpoint temperatures, flow and heat capacity supplied, SCC now solves the shared
heat input together with intermediate temperatures. Each round checks the total
heat against the independent reference of 120,000 W. Exhaustive still rejects
that request. Finding the unknown flow remains a coupled nonlinear formulation
and is still expected to be rejected by both solvers. The fixture models,
request values and timing boundaries are unchanged.

## Timing

`test_realisation_failure_recovery.py` runs six routine cases at depth 1. Extended runs cover
18 cases: two solvers, depths 0–2 and three
failure modes. Each timed trial serves two requests on the same initially fresh
analyser:

- **Control:** solve `z = 2*x` backwards, then forwards; both must succeed.
- **Isolation:** request `x` from `z` in `z = x*x`. The current isolator must
  refuse that direction; a subsequent request for `z` from `x` must return 25
  for `x=5`.
- **Backend:** use `z = 2*x` and deliberately refuse compilation of the inverse
  leaf function. Check exactly one refusal, then verify forward evaluation
  returns 10 for `x=5`. The refusal hook is restored after every trial.

These measure exhaustion, error propagation through child boundaries and survival
of another equation direction across requests. They **do not** demonstrate
finding an alternative route for the same request. Two independently supplied
producers can be a structural conflict under SCC validation; those would make an
invalid successful-retry fixture. Unit/tensor failures and successful same-request
route replacement need separate policy-valid fixtures before benchmarking.

The timing scope is the two requests together. Compare recovery cases with their
control at the same depth, rather than comparing directly with a single-request
structural-search measurement. Results use `recovery_scope=new_request_same_analyser`.

```sh
uv run --all-extras pytest benchmarks/test_realisation_failure_recovery.py --benchmark-columns=median,min,max
```

Each structural-search case uses five pedantic rounds, with one analysis per round and no automatic
calibration or warmup. Every round builds a fresh model and enters a fresh
`EvaluationContext` before timing. The timer includes analyser construction,
analysis and realisation. Execution, correctness checks, structural-shape checks
and cleanup are outside it. Every round is checked, including when timing is
disabled with `--benchmark-disable`.

The interpreter is shared between rounds. This measures cold planning state, not
a fresh process; establish a new baseline rather than directly comparing these
numbers with the old subprocess runner. Framework timing and wrapper overhead
also differ. Avoid concurrent benchmark runs when comparing results.

`--timeout=100` uses pytest-timeout to bound each entire parameterised test,
including setup, all rounds, checks and optional counters. It is not the old
per-worker limit. pytest-benchmark's `--benchmark-max-time` does not interrupt a
single slow analysis. Timeout failures are never accepted as coupled rejection.
The timeout plugin may terminate the process on platforms without signal-based
interruption; the runner no longer provides subprocess isolation.

## Select, count and compare

```sh
uv run --all-extras pytest benchmarks --benchmark-only --timeout=100 -k 'siblings and rectangular'
uv run --all-extras pytest benchmarks --benchmark-only --timeout=100 --search-rounds=10
uv run --all-extras pytest benchmarks --benchmark-only --timeout=100 --search-counters --benchmark-json=benchmark-results.json
```

`--search-counters` runs one additional fresh, untimed trial per case. Its counts
are stored under `extra_info.instrumented` in pytest-benchmark's JSON. Timed rounds
are never instrumented. Parameters, checked result, verified-round count and hash
seed are recorded alongside the timings. Machine and commit information are
provided by pytest-benchmark.

For repeatable comparisons, set the hash seed before starting Python and use the
same machine and options:

```sh
PYTHONHASHSEED=0 uv run --all-extras pytest benchmarks --benchmark-only --timeout=100 --benchmark-autosave
PYTHONHASHSEED=0 uv run --all-extras pytest benchmarks --benchmark-only --timeout=100 --benchmark-compare
```

Saved baselines live in the ignored `.benchmarks/` directory. For cProfile, use
`--benchmark-cprofile=cumtime --benchmark-cprofile-loops=1` to preserve fresh trial state.

Benchmark helper regressions live in `tests/benchmarks/`. If `benchmarks` is in
pytest's `testpaths`, a normal `uv run --all-extras pytest` also includes timing runs. Use
`--benchmark-disable` for the combined correctness run without repeated timing.

## Scaling and engineering workloads

`test_network_scaling.py` runs eight routine cases, with both solvers:

| Topology | Routine depth | Extended paired depths | SCC-only stress depth |
| --- | --- | --- | --- |
| Chain | 4 | 4, 8, 16 | 32 |
| Tree | 1 | 1, 2, 3 | 4 |
| Parallel heat exchangers | 1 | 0, 1, 2 | 3 |
| Series heat exchangers | 1 | 1, 2 | — |

The thermal leaf uses `heat = flow * capacity * (outlet - inlet)`. A parallel
wrapper splits heat and flow equally, propagates fluid heat capacity, feeds both
children from the common inlet, and mixes their equal-flow outlets. These are
acausal equations built through the normal modelling API. Values use consistent
SI units; the benchmark does not measure quantity conversion or tensor lowering.

Every round checks the independent network balance
`outlet = inlet + heat / (flow * capacity)`: the default inputs give 315 K.
Extra correctness cases cover zero heat and cooling. Timings exclude fixture
construction, execution, checks and the graph-size inspection. Reports include
actual expanded constraints, unknowns, subsystem instances and leaf counts.
The two solvers must each agree with the analytic reference.

A series wrapper preserves flow, allocates half the heat to each child,
connects the first outlet to the second inlet and exposes the final outlet.
The same whole-network energy balance applies.

Series depth 1 previously exposed multi-second SCC searches; producer-ordering
improvements address those on the updated solver branch. It is now a routine
regression case. Benchmark timings depend on the solver changes present in the
branch being measured. This benchmark-only change includes no solver fixes.

```sh
uv run --all-extras pytest benchmarks/test_network_scaling.py --benchmark-columns=median,min,max
uv run --all-extras pytest benchmarks/test_network_scaling.py --search-counters --benchmark-json=scaling.json
uv run --all-extras pytest benchmarks/test_network_scaling.py --search-extended -k 'series and depth1' --search-rounds=1 --timeout=15
```

These small deterministic networks broaden coverage but do not establish
production-scale performance for arbitrary engineering models. Interpret scaling
by topology and graph size, rather than combining all cases into one score.


### Difficult request directions and network shapes

Run the additional families with:

```bash
uv run --all-extras pytest benchmarks/test_heat_exchanger_requests.py --search-counters --benchmark-columns=median,min,max
```

Routine runs select one nested size per family, giving 10 cases.
`--search-extended` runs all 30 cases, preserving every earlier size. Both solvers
receive the same model, request and scalar input values. The timing lifecycle,
fresh contexts, per-round verification and separate counters match the other
search benchmarks. `--timeout=30` bounds each pytest case; timeouts fail.

| Family | Request and network | Expected behaviour | What it probes |
| --- | --- | --- | --- |
| `reverse` | Series exchangers; supply outlet, heat, flow and capacity; request inlet. | Success: 300 K. | Whether matching follows the supplied information backwards through nested children. |
| `heat` | Series exchangers; supply inlet, outlet, flow and capacity; request total heat. | Reject unsupported coupled execution. | A shared unknown connects both children and intermediate temperatures; the normal forward direction cannot resolve it. |
| `flow` | Series exchangers; supply inlet, outlet, heat and capacity; request shared flow. | Reject unsupported coupled execution. | The same coordination problem with flow appearing as a factor in every exchanger balance. |
| `mixed` | Alternate series and parallel layers; supply inlet, heat, flow and capacity; request outlet. | Success: 315 K. | Dependencies that run along series connections and reconverge at parallel mixing equations. |
| `unanchored` | Series exchangers; supply heat, flow and capacity, but neither temperature; request outlet. | Reject an underconstrained target. | Terminating an impossible search when temperature differences are determined but absolute temperatures are not. |

All cases use capacity 4,000 J/(kg K), flow 2 kg/s and total heat 120,000 W,
where supplied. The reference temperatures are inlet 300 K and outlet 315 K.
For success cases the reference comes from the whole-network energy balance,
`outlet - inlet = heat / (flow * capacity)`, independently of solver output.

`heat` and `flow` have unique physical answers (120,000 W and 2 kg/s), but a
unique answer does not imply an acyclic execution plan. In a two-exchanger
series network, the intermediate temperature and the shared unknown must be
solved together. These are rejection benchmarks until coupled solving is
implemented; they must eventually become numeric success benchmarks.

`unanchored` is different: adding an arbitrary constant to every temperature
preserves all equations, so no unique outlet temperature exists. SCC must
report an underconstrained problem, including through its normal error
wrapping. The exhaustive solver has only a generic no-acyclic-plan error;
that is a weaker diagnostic and is recorded as such. Unrelated isolation,
compilation or other analysis failures do not count as correct rejections.

Depth counts binary wrapper layers: depth 0 has one exchanger and depth `d`
has `2**d` exchanger instances. Routine sizes are depth 1 for reverse, heat, flow and unanchored, and
depth 2 for mixed. Extended sizes are depths 1–3 for reverse, heat and flow;
2–4 for mixed; and 0–2 for unanchored. Mixed depth 2 genuinely contains both series
and parallel connections; it is not merely a renamed parallel network.

These cases measure search and rejection with scalar, consistent SI values.
They do not cover unit conversion, tensor shape failures, nonlinear block
execution or successful same-request recovery after a refused realisation.


## Coupled linear engineering benchmarks

The new benchmarks measure successful numerical solves, separately from the
existing search and rejection workloads. Both Python and JAX run every case,
with an explicit-domain version and an inferred-domain version of the same
physical network. All use known positive resistances/conductances, so their
solutions are unique. Source voltages and temperature rises are prescribed;
signed current or heat flow may reverse in the larger shared-load cases.
They do not cover singular, nonlinear or sparse solves.

| File | Timed work | Work outside timing |
| --- | --- | --- |
| `test_coupled_linear_analysis.py` | Fresh analyser construction, structural planning, realisation and chaining through `get_evaluation` | Model construction, input creation and domain registration; numerical execution and checks |
| `test_coupled_linear_evaluation.py` | Warm public `Implementation.evaluate`, including compilation-cache lookup, validation, alignment, assembly, numerical solve, lifting and JAX completion | Model construction, one compilation/warm-up execution and all numerical checks |
| `linear_models.py` | Shared fixtures, lifecycle and independent analytic references | Not a timed test file |

These scopes differ deliberately from the existing search benchmarks, which
stop at `BackendCase` construction. Cold linear timings include Bilt callable
chaining, but exclude first device execution and JAX primitive compilation.
Warm timings represent the public evaluation path, not bare `linalg.solve`.
JAX results are synchronized with `block_until_ready` and `effects_barrier`;
asynchronous dispatch alone is not reported as solve time. Python runs do not
pay for these synchronization calls.

Every measured round checks **all physical outputs** outside the timer, not
just the requested current or heat flow. Checks cover coherent units, named
output domains, array shapes and numeric answers. For warm runs, the actual
timed result is checked before checking companion outputs. Cold runs also
check the compiled target domain. A failure to plan, compile or solve fails
the benchmark; these cases have no accepted rejection outcome.

### Electrical: source branches feeding a load

Each branch has a known source voltage `E[i]` and series resistance `R`.
The parent supplies the branch voltage balances. A child supplies the load
relation, so current and load voltage must be solved across the boundary:

```text
E[i] = R*I[i] + V
V = Rload*sum(I, branch)        # shared-load variant
```

The **shared** variant is a common bus and one load connected to the same
return as the sources. All branch currents influence one bus voltage. For
`E=[10,12,14] V`, `R=1 ohm` and `Rload=0.5 ohm`, the answer is
`I=[2.8,4.8,6.8] A` and one `V=7.2 V`. Its physical joint system has `N+1`
scalar unknowns for `N` branches.

The **pointwise** variant gives each branch its own load: replace the child
relation with `V[i]=Rload*I[i]`. Each coordinate then has an independent
2-by-2 system. This measures batched pointwise solving rather than a single
coordinate-coupled matrix.

The reference uses the closed-form conductance balance:
`V=Rload*sum(E/R)/(1+Rload*N/R)`, then `I=(E-V)/R`. It does not call either
Bilt analyser or a numerical linear solver.

### Thermal: source, contact and sink temperatures

Each channel has a prescribed source temperature rise `S[i]` above a common
ambient, a source resistance `Rs`, and contact conductance `G`. The parent
connects the source to a child containing the contact and sink relations:

```text
S[i] = H[i] + Rs*Q[i]
Q[i] = G*(H[i] - C)
C = Rk*sum(Q, branch)          # shared-sink variant
```

`H` is the hot contact temperature rise, `C` the cold-side rise, and `Q` the
heat flow. These are steady-state **temperature rises**, not absolute
thermodynamic temperatures. Resistance is in K/W, conductance in W/K, heat
in W and temperature rise in K.

The **shared** variant has one isothermal sink receiving heat from all
channels. With `S=[30,40,50] K`, `Rs=0.5 K/W`, `G=2 W/K`, and
`Rk=0.25 K/W`, it returns `Q=[90,160,230]/7 W`,
`H=[165,200,235]/7 K`, and one `C=120/7 K`. There are `2*N+1`
physical scalar unknowns.

The **pointwise** variant has an independent sink per channel:
`C[i]=Rk*Q[i]`. Each coordinate has a 3-by-3 system. The reference combines
`Rs+1/G` into one branch resistance, applies the closed-form shared or
independent sink balance, and reconstructs `Q` and `H`.

### Sizes, nesting and domain hints

Routine runs use three coordinates with no extra wrapper layers. Extended
runs add two configurations, independently varying size and nesting:

| Coordinates | Extra wrapper depth | Purpose |
| ---: | ---: | --- |
| 3 | 0 | Small routine representative |
| 16 | 0 | More independent pointwise systems, or a larger dense joint system |
| 3 | 2 | More subsystem boundaries and qualified alias equations at fixed physical size |

Depth zero still has a parent and one child containing physical equations.
Each extra wrapper introduces explicit aliases and forwards known coefficients;
it adds no new physical resistance or heat source. Alias rows remain in the
assembled block where required, so the actual matrix can be larger than the
physical unknown counts above. Depth tests measure current representation and
planning costs as well as numerical assembly. They are not larger physical
networks. This suite does not establish scaling for arbitrary mesh topology.

The **hinted** version adds exact `Domain` annotations to unknowns and aliases.
The **inferred** version retains the same unit declarations and equations but
omits those hints. Both are checked against the same analytic reference. Their
cold timings can expose inference overhead; their warm runs should execute the
same physical problem after compilation.

Run just these cases:

```sh
uv run --all-extras pytest benchmarks/test_coupled_linear_analysis.py benchmarks/test_coupled_linear_evaluation.py --benchmark-only --timeout=100
uv run --all-extras pytest benchmarks/test_coupled_linear_analysis.py benchmarks/test_coupled_linear_evaluation.py --search-extended --benchmark-only --search-counters --benchmark-json=linear.json --timeout=100
```

The new selection adds 16 physical/backend/hint configurations in routine mode
and 48 in extended mode, each timed in two phases: **32** and **96** cases.
It reuses `--search-rounds` (default five), `--search-extended` and the existing
trial runner. `--search-counters` adds a separate untimed SCC analysis trial;
no instrumentation is included in the timed calls. Saved JSON records physical
unknown counts (excluding aliases), all expected output values/domains, backend,
hint policy, coordinate count, wrapper depth, target and timing scope.

No existing benchmark models, outcomes or timing boundaries change. No solver,
backend, dependency configuration or default analyser changes are required.

## Nested coupled planning regression

`test_nested_coupled_plan_search.py` exercises three connected subsystems:
an input calculation, a coupled calculation with two jointly determined
unknowns, and an output calculation. Parent equations connect subsystem ports
and introduce alternative producers, making the planning choices non-trivial.

Both variants use the same subsystem graph, supplied values and expected output.
Only the middle-stage equations differ:

- **Coupled:** two linear relationships jointly determine both unknowns.
- **Explicit:** the algebra is rearranged to compute one unknown, then the other.

The expected result is **10.53 MW**. The comparison tests whether planning
performance depends on how equivalent equations are expressed.

The benchmark has a **1,000-plan-attempt limit**, including nested child
requests. Reaching the limit is recorded as `budget_exceeded`, not as a
successful calculation. Other planning failures fail the benchmark. As
planning improves, both formulations should be required to succeed.

```sh
uv run --with pytest-benchmark==5.3.1 pytest benchmarks/test_nested_coupled_plan_search.py --benchmark-only --search-rounds=5 --timeout=30
```

The original application-specific reproduction is archived in the
[benchmark investigation](https://github.com/aviation-impact-accelerator/bilt-fuels/pull/5).
These synthetic equations are for testing structural planning, not validating
a physical process. pytest-benchmark 5.3.1 is used for compatibility with
pytest 9.2.

## Larger coupled groups

`test_coupled_group_planning.py` benchmarks complete 3×3 and 4×4 sparse
linear systems, using fresh implementations and evaluation contexts in each
round. The answer is independently checked (x = 1). These cases check that
coupled-group recognition works beyond the two-equation syngas example.

```sh
uv run --with pytest-benchmark==5.3.1 pytest benchmarks/test_coupled_group_planning.py --benchmark-only --search-rounds=5 --timeout=30
```

The routine coupled linear analysis and evaluation matrix also runs with timing
disabled in pull-request CI. This verifies the benchmark input domains and
analytic reference outputs under both Python and JAX after API migrations.
The extended timing matrix remains a separate performance exercise.

## Subsystem boundary selection

`test_subsystem_boundary_search.py` projects the RWGS outlet onto a scalar
hydrogen channel. The nested formulation has eleven equations and one child
containing the reaction and material balances. The flat control inlines those
balances and removes the port aliases. Both use the same supplied inputs. The
carbon recycle balance gives a reactor feed of 80/3. Half reacts, so the
hydrogen target is `(40/3) * 0.8 * 2 = 64/3`. With half the outlet hydrogen
recycled, the expected outlet is **128/3** in both formulations.

While the parent carbon cycle is unsettled, local settlement can offer sibling
ports that have assignments but are still unavailable. A reversible child
balance can consume one of those ports and create a route that feeds back into
the requested output. The scalar fixture isolates that mechanism from the
tensor and mass-flow routes in the full
[RWGS integration case in #575](https://github.com/bilt-framework/bilt/pull/575).

The first local matching tries established child inputs. If that would need
speculative child search or cannot form a plan, the planner projects the
validated expanded producer directions onto immediate child ports and tries
one weighted matching with those input boundaries. Settlement resolves the
preferred ports and asks the child for a route from those inputs and any
explicitly supplied ports. Plan construction, domain checks, and realisation
still validate the result. If a boundary fails route discovery, settlement
tries its ordinary routes. If the preferred plan fails construction or
realisation, the analyser resumes ordinary matching and retains any compilation
error as diagnostic context. Unavoidable cross-boundary coupling continues
through the qualified planner.

Each fresh trial limits the search to **2,000 matching attempts** and **20,000
dependency resolution entries**, including nested work. JSON metadata records
both counts and the number of planning rejections. Both formulations must
return the reference value within the budgets. The elapsed time includes the
counters and is diagnostic. CI checks one round with timing disabled.

```sh
PYTHONHASHSEED=0 uv run --with pytest-benchmark==5.3.1 pytest benchmarks/test_subsystem_boundary_search.py --benchmark-only --timeout=30 --benchmark-json=subsystem-boundary.json
```

The initial diagnostic in #584 recorded these counts before boundary propagation.

| Planner revision | Formulation | Outcome | Matchings | Resolution entries | Planning rejections |
| --- | --- | --- | ---: | ---: | ---: |
| `main` (`d2177f4c`) | Flat | Solved | 1 | 38 | 0 |
| `main` (`d2177f4c`) | Nested | Matching budget exhausted | 2,000 | 13,575 | 1,994 |
| [#577](https://github.com/bilt-framework/bilt/pull/577) (`050e7929`) | Flat | Solved | 1 | 20 | 0 |
| #577 (`050e7929`) | Nested | Matching budget exhausted | 2,000 | 8,634 | 1,992 |


## Full RWGS integration

`test_recycle_settlement.py` retains the tensor-valued RWGS outlet and product
alongside the isolated carbon loop, embedded carbon, extent, and species
changes. The model uses the same independent scalar and species-flow
references as the original investigation. It exercises both recycle loops,
the child reaction network, and the unused mass-flow branches.

Each request must solve correctly within **100 matching attempts** and **2,000
dependency resolution entries**, including work in child routes. The shared
structural benchmark counters also record planning rejections. CI runs one
correctness round. Use the JSON report to inspect work counts alongside timing.

```sh
PYTHONHASHSEED=0 uv run --with pytest-benchmark==5.3.1 pytest benchmarks/test_recycle_settlement.py --benchmark-only --timeout=30 --benchmark-json=rwgs.json
```


## Physical verification

Run the separate scalar verification workloads with:

```sh
uv run pytest benchmarks/test_physical_verification.py --benchmark-only --benchmark-json=verification.json
```

The twelve cases compare correct and deliberately modified particle, elastic,
mass-flow, heat and efficiency models. They time verification of an existing
implementation (not model construction or numerical solving), five
single-iteration rounds per case. Numeric solvability checks for the particle,
elastic, flow and heat cases are outside the timing. Each case asserts an
independently specified per-property outcome; a formal difference, unknown
and proof are counted separately. The deliberately incorrect models remain
dimensionally consistent. An unknown outcome is not a detected violation or
a false positive, and this suite does not yet measure validated counterexample
coverage. It is a regression workload, not a representative statistical
sample of industrial modelling errors.


After exporting the physical verification benchmark JSON, summarise it with:

```sh
uv run python benchmarks/verification_metrics.py verification.json
```

The benchmark metadata records property-level ground truth independently
of the actual status. The summary reports separate valid/invalid counts,
proof and disproof coverage, formal mismatches, unknowns, false proofs,
false disproofs and model-level detection, plus each case's median latency.
No invalid property is considered detected merely because its proof is
unknown; formal differences are not counted as validated disproofs. Empty
denominators produce JSON null, not zero. The median of case medians is
not a pooled distribution or a comparison with solver runtime. Run all
cases for the full fixture-set baseline; counterexample search and separate
solver timing are future workloads.


### Evidence provenance and model-level labels

Verification benchmark metadata may include one `evidence_origins` entry
per property. The summary cross-tabulates origins and mathematical statuses,
and reports the proportion of recorded proofs that are gradient-derived or
satisfied by construction. Older records with no origins are explicitly
counted as missing, not assumed to be independent checks.

An optional independently assigned `model_correct` boolean distinguishes
physical model correctness from the truth of the selected properties.
For example, consistently doubling kinetic energy and momentum can leave
all current mechanics properties true while producing incorrect values.
Such a case belongs in `incorrect_all_proven`, not `correct_all_proven`.
Older benchmark records fall back to the conjunction of their property
truth labels; this is only correctness with respect to the tested laws.

## Native compiler migration baseline

The native compiler migration ([#63](https://github.com/bilt-framework/bilt/issues/63))
uses the existing structural and numerical benchmark matrix, plus
`test_symbolic_compiler.py`. See the [native compiler conventions](../rust/README.md).

The symbolic benchmarks deliberately use internal compiler operations,
not public modelling or numerical execution. They measure separate scopes:

| Case | Sizes | Timed work |
| --- | --- | --- |
| Construct / intern-hit | 16, 128, 1024 symbols | Atom and tree construction, with no retained expression vs an already retained DAG |
| Distinct subtrees / occurrences | 16, 128, 1024 distinct products | Traverse an existing shared DAG, with each product referenced twice |
| Affine extraction | 16, 128 unknowns | Extract coefficients and a constant from an existing expression |
| Isolation | 16, 128 known terms | Isolate one target from an existing equality |
| Differentiation | 16, 128 terms | Generate the symbolic directional derivative |
| Native DAG import (PR 2 onwards) | 16, 128, 1024 distinct products | Extract an existing shared DAG and validate/copy it through PyO3 |
| Native distinct subtrees (PR 3 onwards) | 16, 128, 1024 distinct products | Same result as the Python distinct-subtrees benchmark, with native reuse or import |
| Forest symbol dependencies (PR 3 onwards) | 16, 128, 1024 common symbols; 16 roots | Return exact name sets for every root |
| Forest occurrence counts (PR 3 onwards) | 16, 128, 1024 common products; 16 roots | Return exact target occurrence counts for every root, retaining sharing and repeated edges |
| Tensor block boundary (PR 7 onwards) | 1, 8, 32 pairs of qualified rows | Three classifications of coupled reduction and pointwise equations, including native import and reuse |
| Affine block boundary (PR 4 onwards) | 1, 8, 32 pairs of qualified rows | Complete affine coefficient and RHS extraction with Python dependencies or one native import and leaf-dependency pass |

These cases reuse the checked-trial runner: input preparation and
mathematical/structural assertions are outside the timer, and every
measured round is checked. The interpreter is shared. Weak interners
are not cleared globally (which would invalidate retained model
expressions); the construction case deliberately does not retain its
output into the next round. It is not a fresh-process cold-start test.

The native import case measures the complete boundary transfer, including
Python traversal, identity-table construction, payload encoding, FFI and
native graph validation. It is not expected to beat the Python traversal
case by itself; future native passes should reuse an imported graph and
include transfer costs in their end-to-end comparisons.

The native distinct-subtree cases extend the existing Python traversal
case with the same shared expression and result. The two forest cases
compare three modes on identical input and output:
`python` uses the existing Python operations; `native-reused` prepares
the native graph outside the timer; `native-import` includes the full
graph import and the query in the timer. Both native cases include
translation of the result back to Python. The workload deliberately
shares a large common subexpression across 16 roots. Compare all three
modes at the same size; these are not a general claim about cold model
compilation performance. The benchmark groups and parameter IDs identify
the operation and mode.

### Integrated compiler comparison

`test_affine_block_boundary` compares equivalent extraction results on
synthetic qualified blocks. It includes validation, dependency analysis,
coefficient/RHS construction and translation; the equations are prepared
outside timing. Its rows are independent pairs and it is not a full
planning workload. Single-pass cases preserve the original baseline;
three-pass cases compare repeated Python extraction, repeated native
imports in fresh sessions, and one native session reusing the forest and
completed forms.

`test_tensor_block_boundary` measures the complete coupled-block classifier
for rows that require linear tensor operators. It verifies the original
receiver trees, row order and unknown columns outside timing. The historical
`python` mode means the private reference Python affine strategy followed by
native tensor validation; `native` and `native-uncached` also use native
affine construction, with reused or fresh sessions respectively. The old
Python tensor algorithm is no longer executed in production.

`test_native_block_compilation` in `test_coupled_linear_analysis.py` uses
existing physical electrical and thermal model fixtures, including a
nested pointwise block and a reduction requiring tensor-operator
fallback. The selected strategy now spans the entire cold analysis
request, rather than patching only the realiser. Both modes time cold
analyser construction, planning, realisation and chaining, and check the
numerical answers, domains and units outside timing. The native mode
includes full graph import and result translation, computing dependencies,
affine coefficients and RHS expressions in Rust. Definite affine rejections
are translated from native diagnostics; only indeterminate rows require
Python arithmetic. Numerical work remains in the backend.

Run the comparison with a fixed environment and export distributions:

```sh
uv run pytest benchmarks/test_coupled_linear_analysis.py -k test_native_block_compilation --benchmark-only --search-rounds=10 --timeout=30 --benchmark-json=../native-block-compilation.json
uv run pytest benchmarks/test_symbolic_compiler.py -k 'test_affine_block_boundary or test_tensor_block_boundary' --benchmark-only --search-rounds=10 --timeout=30 --benchmark-json=../native-block-extraction.json
```

The existing CI benchmark lane also reports a bounded five-round sample
for the extraction and cold block compilation cases. The timings are
informational (shared-runner noise and hybrid implementation limit
conclusions); only successful execution and numerical correctness are
enforced. Use repeat measurements on a controlled machine before enabling
a caller or claiming a speedup.

The paired native-block performance workflow runs the PR base and candidate
on one runner, in baseline/candidate/candidate/baseline order, with both
locked environments built before timing. It measures the actual default
compiler on physical cold-analysis and warm-evaluation cases (including
larger and nested cases), and compares explicit Python-affine and
native-affine strategies at the synthetic boundary. It saves raw timing
distributions and summarizes medians; timing remains informational rather
than a flaky automated pass/fail threshold.

### Repeated-target scalar isolation

`test_native_affine_isolation` in `test_symbolic_compiler.py` times the full
`isolate()` operation on a repeated target with 2, 16 or 128 symbolic
coefficients. The input relation is prepared outside timing; initial
simplification, occurrence analysis, affine analysis, native import and
RHS translation (when applicable), and final simplification are included.
The expected isolated expression is checked outside timing.

`test_scalar_affine_compilation` measures cold model planning, repeated-
target isolation, numerical lowering and callable construction for a direct
equation and a two-equation chain. It builds a fresh model and evaluation
context before every timed round and checks the compiled scalar domain
and numeric result afterward. Both harnesses compare the default native
strategy with the retained reference isolation path, selected outside
timing. The CI benchmark lane reports ten-round samples of both strategies.

### Single-occurrence inverse-rule isolation

`test_native_inverse_isolation` compares the full public-internal isolator
with the retained Python reference on zero, one, eight and 32 alternating
inverse operations. Timings include occurrence analysis, import, normalisation, inverse
rules and RHS translation; the zero-step case exercises the existing
no-import fast path. `test_scalar_inverse_compilation` compares complete
cold direct and chained compilation, including planning and numerical
lowering, with the same isolation implementation selected outside timing.
All cases verify the expression identity or numerical output. The paired
base/head CI workflow compares the standalone repeated-target and inverse
benchmarks as well as the original `test_symbolic_isolation` benchmarks. The
reference strategy calls the independent Python isolator directly; native
base/head rows provide the migration performance comparison.

### Cross-pass forest reuse

`test_symbolic_forest_reuse` classifies two overlapping two-row equation
sets, then isolates two individual rows. The shared variant uses a fresh
request-local symbolic compiler session per round; the fresh-import variant
imports each forest separately. Both use native arithmetic and time
classification, isolation, graph preparation and result translation.
The common known expression contains 1, 16 or 128 terms. Every round
checks the isolated expression identities against the reference, and the
correctness suite independently checks the projected and extended block
verdicts, including row order and multiplicity. These timings are
informational. The paired workflow additionally compares existing cold
scalar-compilation cases on both revisions.

### Settled dependency planning

`test_native_dependency_planning` in `test_coupled_group_planning.py`
compares the full native dependency-closure and SCC schedule query (including
ID construction, transfer and result decoding) against the independent
Python/rustworkx reference. Cases include one-step and longer chains,
coupled blocks, and a sparse target closure in a much larger assignment.
The ordered blocks are checked after every trial. Run the informational
timing lane in CI; the paired base/head workflow also measures existing
cold coupled-group, nested coupled-plan, subsystem-boundary and recycle
settlement cases, so a faster isolated query is not taken as evidence
of faster complete planning.

### Native incidence and structural scopes

`test_native_incidence_scope` in `test_coupled_group_planning.py` measures
a single import of indexed incidence rows and one or sixteen distinct
scope queries on the same owner. The Python/rustworkx reference uses the
same row data, supplied attributes and requested outputs. The fixtures
include directed transforms, child boundaries and sparse closures, and
every trial verifies complete selected rows, child ports and visible
attributes. Python model-to-ID preparation is outside this microbenchmark;
the paired cold nested/coupled analysis and evaluation cases cover that
cost, graph-view materialisation and the rest of the compiler.

### Collecting a baseline

Use the first revision containing this harness (before any compiler
implementation changes) as the baseline. Compare subsequent revisions on
the same machine with the same locked dependencies, Python version, Rust
build profile, backend and benchmark options. Avoid concurrent builds and
benchmarks. Record the exact commits and retain pytest-benchmark JSON
outside the checkout. For example:

```sh
uv sync --locked --all-extras --all-groups
export PYTHONHASHSEED=0
export UV_LOCKED=1

uv run pytest benchmarks/test_symbolic_compiler.py --benchmark-only --search-rounds=10 --timeout=100 --benchmark-json=../symbolic-before.json

uv run pytest benchmarks/test_nested_equation_search.py benchmarks/test_network_scaling.py benchmarks/test_nested_coupled_plan_search.py benchmarks/test_subsystem_boundary_search.py benchmarks/test_recycle_settlement.py benchmarks/test_coupled_group_planning.py benchmarks/test_coupled_linear_analysis.py benchmarks/test_coupled_linear_evaluation.py benchmarks/test_compact_incidence.py --benchmark-only --search-rounds=10 --timeout=100 --benchmark-json=../compiler-before.json
```

After a migration, repeat on the candidate revision with
`symbolic-after.json` and `compiler-after.json`. Where feasible alternate
baseline/candidate runs (A/B/B/A) to expose machine variance, rather
than claiming a speedup from a single pair of medians. Keep isolated
symbolic results separate from cold planning/realisation, warm public
evaluation (which includes cache lookup and numerical execution), and
initial JAX compilation. A warm evaluation is not a pure kernel timing.
For application-level changes, use a fixed representative CYOF workload
and report first and repeated evaluation separately.

Use raw distributions, checked outcomes and relevant work counts (the
existing `--search-counters` option adds an untimed diagnostic trial) to
interpret any regression. If profiling shows a different bottleneck, use
that evidence to reorder the migration. Synthetic microbenchmarks are
not a substitute for the full compiler and numerical regression suite.

Pull-request CI runs the new symbolic cases with timing disabled and one
round to check their mathematical and structural expectations. This is
a correctness gate, not a published timing baseline.


Native structural decomposition (PR 16) adds
`test_native_dm_decomposition` to the structural compiler boundary suite.
It compares the former graph assembly and Python alternating region
traversal (including rustworkx maximum matching) against native indexed
incidence import, matching, and decomposition, with identical expected
regions checked on every round. Cases cover a singleton, sparse chains and
a rectangular deficient graph. The paired base/head workflow continues
to compare existing nested/coupled end-to-end analysis; the new isolated
case runs on the head only. No weighted execution matching is changed.


PR 17 adds `test_native_candidate_matching` for weighted execution
candidate graph construction and repeated edge-removal matches. The
independent legacy Python rustworkx graph is compared to the same
rustworkx-core matcher called inside the native compiler, including
incidence import and result transfer. Every round checks exact selected
edge sets. The paired CI workflow retains its existing end-to-end cases;
the new isolated comparison runs on the head only.

PR 18 adds `test_native_coupling_proof` to compare indexed perfect matching
and target-relevant SCC discovery with the previous rustworkx graph
construction. The existing coupled and nested end-to-end benchmarks
remain the paired base/head performance checks.

PR 19 adds `test_native_producer_hints` for the partial matching and lazy
closed ancestor-candidate query, compared to the previous graph assembly.
The paired end-to-end benchmarks continue to measure default inference
and route selection.

## Bounded coordinate planning

The partial tensor cases prescribe alternating coordinates on opposite sides
of a pointwise equality. At sizes 16 and 128, each case checks the selected
coordinates, cache identity or reconstructed tensor. The cold case creates
a fresh implementation outside timing. The cached case repeats the public
plan request. Warm evaluation uses a fresh model instance with a warmed
implementation and includes instance construction, lifting and execution.

For a comparison, use the same benchmark file on both revisions and build
each native extension in release mode. Run on the same core with a fixed
hash seed and one BLAS thread. Keep JSON outside the checkout.

```sh
PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked --all-extras pytest \
  benchmarks/test_compact_incidence.py benchmarks/test_nested_coupled_plan_search.py \
  benchmarks/test_coupled_linear_evaluation.py \
  -k 'partial_coordinates or nested_coupled or electrical-pointwise-hinted-python' \
  --benchmark-only --search-rounds=50 --benchmark-json=../coordinate-run.json
```

### Migration comparison

Linux x86-64, CPython 3.15.3, Python backend. Compare main at `d85fd7f`
with the implementation through `26d8ed2`. Two A/B/B/A cycles gave 200
observations per revision per case. Cold plans improved, but unrelated
controls also shifted by 7–10%. A second comparison kept one interpreter
per revision on the same core, alternated which ran first and discarded
two warm-up pairs. Each of the remaining 32 pairs compared the median of
eight calls per revision. The final column is the median of the paired
percentage changes. Negative numbers mean less time.

| Workload | First run, pooled change | Paired repeat |
| --- | ---: | ---: |
| Cold coordinate plan, 16 | −18.9% | −20.6% |
| Cold coordinate plan, 128 | −7.1% | −10.4% |
| Cached plan, 16 | +1.6% | −0.4% |
| Cached plan, 128 | +4.8% | +0.7% |
| Warm evaluation, 16 | +4.5% | −0.5% |
| Warm evaluation, 128 | +7.1% | −0.6% |
| Nested explicit planning | +8.1% | +0.2% |
| Nested coupled planning | +9.5% | +0.2% |
| Warm electrical evaluation | +7.2% | −1.1% |

Cold planning was faster in 32 of 32 pairs at size 16 and 30 of 32 at
size 128. The initial control slowdowns did not recur in the paired run.
These measurements cover the bounded pointwise fixtures and selected
controls. They do not establish a speedup for general tensor systems,
numerical kernels or first-process startup.
