# Comparative verification benchmarks

Every physical and adversarial workload runs in proof-only and bounded
counterexample-search modes. The numerical model and truth labels are
identical between modes. The timed operation is verification, with the
default budget of 256 points per residual. Numerical checks, ground truth,
search accounting and result assertions are outside the timed interval.

```sh
uv run pytest benchmarks/test_physical_verification.py benchmarks/test_adversarial_verification.py --benchmark-only --benchmark-json=verification.json
```

The 20 models produce 40 timed cases. Exported metadata includes
`verification_mode` (proof or search), `searched_properties`,
`examined_points`, `rejected_witnesses`, `exhausted_searches`,
`validated_witnesses` and `max_counterexample_points`. Compare modes
separately: pooling them obscures search coverage and runtime overhead.
The correlated errors deliberately pass the available properties in
both modes. Unsupported reciprocal models remain unknown.

The CI benchmark lane also executes these cases with timing disabled.
No runtime measurements are claimed from that correctness run.
