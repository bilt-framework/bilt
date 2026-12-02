# Network representation benchmark (#602)

This is the first controlled comparison on production Bilt, not a benchmark
of unimplemented proposal APIs. It models N identical resistors in parallel
using either ordinary equations connecting individual scalar child ports, or
a single named tensor of branch currents with a shared voltage and a sum
constraint. The scalar tree reuses definitions, not physical leaf results.
Both have the same branch resistance, voltage and aggregate current. No
equivalent-resistance transform or manual inverse is supplied to Bilt.

Forward: 10 V across N resistors of 100 ohm, request total current N/10 A.
Inverse: prescribe N/10 A, request voltage 10 V using the same equations.
For warm requests, vary the prescribed input by 1–5% and verify each result
against the independent analytical answer. Both directions use the same
implementation; each measurement starts from fresh model definitions.

Run on Linux:

    PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python benchmarks/network_representation.py

Sizes: 10, 100, 1000, 10000; each layout/direction runs in its own process
with a 90-second limit. All cases execute sequentially on the same runner.
Three fresh model constructions and cold public evaluations per successful
case, followed by five warm public evaluations per model. Model construction
and input preparation are excluded from cold and warm evaluation timing;
construction is reported separately. Cold public evaluation includes
planning, compilation, alignment, numerical execution and lifting. Warm
public evaluation includes cache lookup and numerical work. This initial
benchmark does not separate planner, matrix assembly and solver internals.
Peak RSS is a process high-water mark including imports, not incremental
allocation or the peak of a single numerical operation. Raw samples and
medians are recorded. Single-threaded BLAS and fixed hash seed are set in CI.

Every returned result must have the expected units and scalar shape and
match the analytical reference. Analysis rejection and timeout are explicit
outcomes, not numerical timings. Unexpected exceptions or incorrect values
fail the workflow. An analysis rejection is not proof that the mathematical
problem is unsolvable. Report performance ratios only for paired successful
cases. The smoke option runs just size 10.

The network uses homogeneous resistors deliberately to establish a baseline;
more diverse topologies and boundary conditions are needed before drawing
general conclusions. It uses an aggregate current target (not all branch
currents), so it should not be interpreted as full-field solve timing.

## Next stages

- Add the same cases with actual Pins/Connectors once #461's proposed APIs
  are executable. No simulated connector overhead or placeholder timing.
- Compare the incidence-matrix Wheatstone and RWGS inverse contractions
  when #574 supports those requests; #601 currently exposes a causalisation
  failure on its proposal base. Do not replace it with a procedural solver.
- Profile planning, compilation, assembly, solve and lifting separately.
- Add nonuniform resistances, mixed boundary conditions, independent
  conservation residuals, rank-deficient/inconsistent cases and full-field
  requests. Direct structured-operator lowering is a future experimental
  variant, not implemented here. Compare it against the general tensor
  lowering on the same commit with matching acausal requests.
