"""Generate a reproducible paired verification research report."""

# ruff: noqa: INP001 - standalone JSON reporting module.

import argparse
import json
import sys
from pathlib import Path
from statistics import median
from typing import Any

from verification_metrics import summarise


def _case_name(fullname: str, mode: str) -> str:
    # The module-level parametrisation appends the mode to pytest's case ID.
    if fullname.endswith(f"-{mode}]"):
        return fullname.removesuffix(f"-{mode}]") + "]"
    if fullname.endswith(f"[{mode}]"):
        return fullname.removesuffix(f"[{mode}]")
    msg = f"Cannot identify paired benchmark {fullname!r} for mode {mode!r}."
    raise ValueError(msg)


def _pairs(document: dict[str, Any]) -> dict[str, dict[str, dict[str, Any]]]:
    pairs: dict[str, dict[str, dict[str, Any]]] = {}
    for row in document["benchmarks"]:
        if row.get("group") != "physical-verification":
            continue
        mode = row["extra_info"].get("verification_mode")
        if mode not in ("proof", "search"):
            msg = "Expected explicit proof/search benchmark modes."
            raise ValueError(msg)
        name = _case_name(row["fullname"], mode)
        pair = pairs.setdefault(name, {})
        if mode in pair:
            msg = f"Duplicate {mode} benchmark for {name!r}."
            raise ValueError(msg)
        pair[mode] = row
    if not pairs:
        msg = "No paired verification benchmarks found."
        raise ValueError(msg)
    for name, pair in pairs.items():
        if set(pair) != {"proof", "search"}:
            msg = f"Incomplete benchmark pair for {name!r}."
            raise ValueError(msg)
        baseline = pair["proof"]["extra_info"]
        searched = pair["search"]["extra_info"]
        if any(baseline.get(key) != searched.get(key) for key in ("property_truth", "model_correct", "family")):
            msg = f"Ground truth differs between modes for {name!r}."
            raise ValueError(msg)
    return pairs


def compare(document: dict[str, Any]) -> dict[str, Any]:
    """Compare identical benchmark cases without pooling modes."""
    pairs = _pairs(document)
    summaries = {
        mode: summarise({"benchmarks": [pair[mode] for pair in pairs.values()]}) for mode in ("proof", "search")
    }
    ratios = {}
    for name, pair in sorted(pairs.items()):
        proof = float(pair["proof"]["stats"]["median"])
        search = float(pair["search"]["stats"]["median"])
        if proof <= 0 or search <= 0:
            msg = f"Nonpositive benchmark latency for {name!r}."
            raise ValueError(msg)
        ratios[name] = search / proof
    return {
        "paired_models": len(pairs),
        "modes": summaries,
        "median_paired_runtime_ratio": median(ratios.values()),
        "case_runtime_ratios": ratios,
        "search_work": {
            key: sum(pair["search"]["extra_info"][key] for pair in pairs.values())
            for key in (
                "searched_properties",
                "examined_points",
                "rejected_witnesses",
                "exhausted_searches",
                "validated_witnesses",
            )
        },
    }


def _percentage(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def render_markdown(report: dict[str, Any]) -> str:
    """Render measured coverage, provenance, work and paired timing."""
    lines = [
        "# Verification benchmark report",
        "",
        f"Paired engineering models: {report['paired_models']}",
        "",
        "| Metric | Proof only | With search |",
        "| --- | ---: | ---: |",
    ]
    metrics = (
        ("Valid property proof coverage", "valid_proof_coverage"),
        ("Invalid property disproof coverage", "invalid_disproof_coverage"),
        ("Invalid property formal mismatch rate", "invalid_formal_mismatch_rate"),
        ("False proof rate", "false_proof_rate"),
        ("False disproof rate", "false_disproof_rate"),
        ("Unknown rate", "unknown_rate"),
    )
    for label, key in metrics:
        proof, search = (_percentage(report["modes"][mode]["property_metrics"][key]) for mode in ("proof", "search"))
        lines.append(f"| {label} | {proof} | {search} |")
    lines.extend(
        (
            "",
            "## Physical model correctness and evidence",
            "",
            "| Metric | Proof only | With search |",
            "| --- | ---: | ---: |",
        )
    )
    for label, key in (
        ("Incorrect models with all properties proven", "incorrect_all_proven"),
        ("Incorrect models with a validated violation", "incorrect_detected"),
    ):
        proof, search = (report["modes"][mode]["model_counts"].get(key, 0) for mode in ("proof", "search"))
        lines.append(f"| {label} | {proof} | {search} |")
    for label, key in (
        ("Proofs by construction", "by_construction_share_of_recorded_proofs"),
        ("Gradient-derived proofs", "gradient_derived_share_of_recorded_proofs"),
    ):
        proof, search = (_percentage(report["modes"][mode]["evidence_metrics"][key]) for mode in ("proof", "search"))
        lines.append(f"| {label} | {proof} | {search} |")
    lines.extend(("", "## Search work", ""))
    lines.extend(f"- {key.replace('_', ' ')}: {value}" for key, value in report["search_work"].items())
    lines.extend(
        (
            "",
            "## Runtime",
            "",
            f"Median paired search/proof runtime ratio: {report['median_paired_runtime_ratio']:.3f}.",
            "",
            "| Benchmark case | Search/proof ratio |",
            "| --- | ---: |",
        )
    )
    lines.extend(f"| `{name}` | {ratio:.3f} |" for name, ratio in report["case_runtime_ratios"].items())
    lines.extend(
        (
            "",
            "These are conditional property checks on the selected corpus, not estimates of real-world error prevalence.",
            "A formal mismatch is not a validated disproof. Properties proven by construction need not provide independent",
            "physical evidence. Unsupported or unresolved cases are not classified as correct.",
            "Timings use per-case medians, not pooled raw observations.",
        )
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    """Read benchmark JSON and emit a Markdown report or structured JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = compare(json.loads(args.path.read_text(encoding="utf-8")))
    sys.stdout.write(json.dumps(report, indent=2) + "\n" if args.json else render_markdown(report))


if __name__ == "__main__":
    main()
