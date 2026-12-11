# Reproducible verification reporting

Use a pytest-benchmark JSON export containing paired proof-only and search
runs. Both modes must have identical case identities, ground truth and
model correctness labels. Missing or duplicate pairs are rejected.

```sh
uv run python benchmarks/verification_report.py verification.json > verification-report.md
uv run python benchmarks/verification_report.py verification.json --json > verification-summary.json
```

The report separates property truth from model correctness, includes
evidence origins and bounded search work, and uses the median of paired
runtime ratios rather than the ratio of pooled measurements. Unknown
results and formal mismatches are not validated disproofs. No results
are fabricated from a correctness-only CI run. The report generator is
independent of benchmark execution; synthetic data exercise its contract.
