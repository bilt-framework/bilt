"""Summarize paired benchmark distributions; timing is informational."""

# ruff: noqa: INP001, T201 - standalone script writing a CI summary

import json
import sys
from pathlib import Path
from statistics import median


def load(path: Path, revision: str) -> dict[str, list[float]]:
    """Aggregate raw samples from the two runs of this revision."""
    samples: dict[str, list[float]] = {}
    for trial in (1, 2):
        report = json.loads((path / f"{revision}-{trial}.json").read_text(encoding="utf-8"))
        for result in report["benchmarks"]:
            samples.setdefault(result["name"], []).extend(result["stats"]["data"])
    return samples


def main(path: Path) -> None:
    """Write a Markdown report using medians rather than best-case timings."""
    baseline = load(path, "baseline")
    candidate = load(path, "candidate")
    print("## Paired native-block benchmark medians")
    print()
    print("Two 10-round samples per revision, run in baseline/candidate/candidate/baseline order.")
    print("Physical models exercise the unmodified default compiler on each revision.")
    print(
        "Synthetic blocks compare the baseline Python-affine strategy to the candidate native-affine strategy. "
        "Native-to-native rows separately measure changes to the native implementation."
    )
    print()
    print(
        "For scalar isolation, compare native-to-native cases for migration performance; "
        "reference rows track the independent Python harness, which may change across revisions."
    )
    print()
    print("| Base → candidate case | Base (ms) | Candidate (ms) | Change |")
    print("|---|---:|---:|---:|")
    for name, before in sorted(baseline.items()):
        # The synthetic harness has explicit strategies, whereas physical
        # analysis/evaluation benchmarks inherit the actual compiler default.
        if name.startswith(("test_affine_block_boundary", "test_tensor_block_boundary")):
            if "uncached" in name:
                continue
            after_name = name.replace("python", "native", 1)
        else:
            after_name = name
        after = candidate[after_name]
        base_ms, candidate_ms = median(before) * 1000, median(after) * 1000
        comparison = f"`{name}`" if name == after_name else f"`{name}` → `{after_name}`"
        print(f"| {comparison} | {base_ms:.4f} | {candidate_ms:.4f} | {candidate_ms / base_ms - 1:+.1%} |")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
