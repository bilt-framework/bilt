"""Summarise verification benchmarks without confusing unknown with disproof."""

# ruff: noqa: INP001 - standalone benchmark module, consistent with benchmark imports.

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import MutableMapping

_STATUSES = frozenset({"proven", "disproven", "different", "unknown", "unmatched", "not_applicable"})
_ORIGINS = frozenset({"direct_equations", "gradient_derived", "by_construction", "unavailable"})


def record_outcomes(extra_info: MutableMapping[str, object], truth: tuple[bool, ...], actual: tuple[str, ...]) -> None:
    """Record ground truth independently of mathematical verification outcomes."""
    if not truth or len(truth) != len(actual) or not set(actual) <= _STATUSES:
        msg = "Verification outcomes require one recognised status per labelled property."
        raise ValueError(msg)
    extra_info["property_truth"] = list(truth)
    extra_info["property_status"] = list(actual)


def record_evidence_origins(extra_info: MutableMapping[str, object], origins: tuple[str, ...]) -> None:
    """Record the origin of each verification result in property order."""
    actual = extra_info.get("property_status")
    if not isinstance(actual, list) or len(actual) != len(origins) or not set(origins) <= _ORIGINS:
        msg = "Evidence origins require one recognised origin per recorded outcome."
        raise ValueError(msg)
    extra_info["evidence_origins"] = list(origins)


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def summarise(document: dict[str, object]) -> dict[str, object]:  # noqa: C901
    """Aggregate property and model metrics from pytest-benchmark JSON.

    Ground truth comes from the benchmark fixtures, never from verification
    status. Formal mismatches remain distinct from validated disproofs.
    Latencies are the per-case median seconds, not pooled raw measurements.
    """
    rows = document.get("benchmarks")
    if not isinstance(rows, list):
        msg = "Expected pytest-benchmark JSON with a benchmarks list."
        raise TypeError(msg)
    properties: Counter[tuple[bool, str]] = Counter()
    models: Counter[str] = Counter()
    latencies: dict[str, float] = {}
    for row in rows:
        if row.get("group") != "physical-verification":
            continue
        info = row["extra_info"]
        truth = info["property_truth"]
        actual = info["property_status"]
        if (
            not truth
            or len(truth) != len(actual)
            or any(not isinstance(value, bool) for value in truth)
            or not set(actual) <= _STATUSES
        ):
            msg = "Invalid property truth or outcome metadata."
            raise ValueError(msg)
        properties.update(zip(truth, actual, strict=True))
        correct = info.get("model_correct", all(truth))
        if not isinstance(correct, bool):
            msg = "Model correctness metadata must be boolean."
            raise TypeError(msg)
        models["correct" if correct else "incorrect"] += 1
        if all(status == "proven" for status in actual):
            models["correct_all_proven" if correct else "incorrect_all_proven"] += 1
        if correct and any(status == "disproven" for status in actual):
            models["correct_false_disproof"] += 1
        if any(not valid and status == "disproven" for valid, status in zip(truth, actual, strict=True)):
            models["incorrect_detected"] += 1
        if any(not valid and status == "different" for valid, status in zip(truth, actual, strict=True)):
            models["incorrect_formal_mismatch"] += 1
        name = row["fullname"]
        if name in latencies:
            msg = f"Duplicate benchmark case {name!r}."
            raise ValueError(msg)
        latencies[name] = float(row["stats"]["median"])
    if not latencies:
        msg = "No physical-verification benchmarks found."
        raise ValueError(msg)
    valid = sum(count for (truth, _), count in properties.items() if truth)
    invalid = properties.total() - valid
    unknown = sum(
        count for (_, status), count in properties.items() if status in ("unknown", "unmatched", "not_applicable")
    )
    return {
        "property_counts": {
            "valid": {status: properties[True, status] for status in sorted(_STATUSES)},
            "invalid": {status: properties[False, status] for status in sorted(_STATUSES)},
        },
        "model_counts": dict(sorted(models.items())),
        "evidence_metrics": _summarise_origins(rows),
        "property_metrics": {
            "valid_proof_coverage": _ratio(properties[True, "proven"], valid),
            "invalid_disproof_coverage": _ratio(properties[False, "disproven"], invalid),
            "invalid_formal_mismatch_rate": _ratio(properties[False, "different"], invalid),
            "false_disproof_rate": _ratio(properties[True, "disproven"], valid),
            "false_proof_rate": _ratio(properties[False, "proven"], invalid),
            "unknown_rate": _ratio(unknown, properties.total()),
        },
        "model_metrics": {
            "correct_all_proven_rate": _ratio(models["correct_all_proven"], models["correct"]),
            "incorrect_detected_rate": _ratio(models["incorrect_detected"], models["incorrect"]),
            "incorrect_formal_mismatch_rate": _ratio(models["incorrect_formal_mismatch"], models["incorrect"]),
            "correct_false_disproof_rate": _ratio(models["correct_false_disproof"], models["correct"]),
        },
        "timing": {
            "unit": "seconds",
            "median_of_case_medians": median(latencies.values()),
            "case_medians": dict(sorted(latencies.items())),
        },
    }


def _summarise_origins(rows: list[object]) -> dict[str, object]:
    """Report provenance coverage separately from validity and model correctness."""
    origins: Counter[tuple[str, str]] = Counter()
    missing = 0
    for row in rows:
        if not isinstance(row, dict) or row.get("group") != "physical-verification":
            continue
        info = row["extra_info"]
        actual = info["property_status"]
        recorded = info.get("evidence_origins")
        if recorded is None:
            missing += len(actual)
            continue
        if len(recorded) != len(actual) or not set(recorded) <= _ORIGINS:
            msg = "Invalid evidence origin metadata."
            raise ValueError(msg)
        origins.update(zip(recorded, actual, strict=True))
    proven = sum(origins[origin, "proven"] for origin in _ORIGINS)
    return {
        "counts_by_origin_and_status": {
            origin: {status: origins[origin, status] for status in sorted(_STATUSES)} for origin in sorted(_ORIGINS)
        },
        "missing_origin_count": missing,
        "recorded_origin_count": origins.total(),
        "by_construction_share_of_recorded_proofs": _ratio(origins["by_construction", "proven"], proven),
        "gradient_derived_share_of_recorded_proofs": _ratio(origins["gradient_derived", "proven"], proven),
    }


def main() -> None:
    """Read an exported benchmark JSON and print the structured metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    report = summarise(json.loads(args.path.read_text(encoding="utf-8")))
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
