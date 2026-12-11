# Adversarial verification corpus

Run alongside the original verification cases:

```sh
uv run pytest benchmarks/test_physical_verification.py benchmarks/test_adversarial_verification.py --benchmark-only --benchmark-json=verification.json
```

Eight additional cases exercise correlated constitutive errors, gradient
provenance, incorrect derivative boundaries, symmetry and unsupported
reciprocal relations. Every case checks an independently calculated
numerical output outside the timing interval. The timed work is proof-only
verification, not solving. Property truth is labelled independently from
the status; `model_correct` records physical correctness separately.
`evidence_origins` records the provenance of each result.

| Family | Cases | Expected proof-only behaviour |
| --- | --- | --- |
| Correlated mechanics | 3 | All necessary properties proven, including two physically incorrect models |
| Incorrect derivative boundary | 1 | Formal mismatch despite dimensionally correct and numerically solvable model |
| Exchange symmetry | 2 | Correct case proven, asymmetric case formally different |
| Reciprocal | 2 | Both unknown; non-polynomial definedness is unsupported |

The correlated cases are not false mathematical proofs: the specified
properties really hold, but the laws do not fully identify the correct
constitutive relation. A proof-only verifier is not expected to disprove
the reciprocal cases. Both have a physically specified positive input
domain; zero is outside the domain.

The corpus uses the existing metadata schema with optional independent
model labels and origins. A summary tool that predates these fields will
not distinguish correlated model errors from correct models. No benchmark
timings or coverage rates are claimed until the suite is executed.
