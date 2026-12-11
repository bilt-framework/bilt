"""Metrics distinguish labelled false properties from actual validated violations."""

import pytest
from verification_metrics import record_evidence_origins, record_outcomes, summarise


def _row(name: str, truth: tuple[bool, ...], actual: tuple[str, ...]) -> dict[str, object]:
    extra: dict[str, object] = {}
    record_outcomes(extra, truth, actual)
    return {"group": "physical-verification", "fullname": name, "extra_info": extra, "stats": {"median": 0.01}}


def test_unknown_and_formal_mismatch_are_not_disproof() -> None:
    result = summarise(
        {
            "benchmarks": [
                _row("correct", (True, True), ("proven", "unknown")),
                _row("incorrect", (False, False, False, True), ("different", "unknown", "disproven", "proven")),
            ]
        }
    )
    assert result["property_metrics"] == {
        "valid_proof_coverage": 2 / 3,
        "invalid_disproof_coverage": 1 / 3,
        "invalid_formal_mismatch_rate": 1 / 3,
        "false_disproof_rate": 0.0,
        "false_proof_rate": 0.0,
        "unknown_rate": 1 / 3,
    }
    assert result["model_metrics"] == {
        "correct_all_proven_rate": 0.0,
        "incorrect_detected_rate": 1.0,
        "incorrect_formal_mismatch_rate": 1.0,
        "correct_false_disproof_rate": 0.0,
    }


def test_false_proofs_and_false_disproofs_count_separately() -> None:
    result = summarise(
        {"benchmarks": [_row("correct", (True,), ("disproven",)), _row("incorrect", (False,), ("proven",))]}
    )
    assert result["property_metrics"] == {
        "valid_proof_coverage": 0.0,
        "invalid_disproof_coverage": 0.0,
        "invalid_formal_mismatch_rate": 0.0,
        "false_disproof_rate": 1.0,
        "false_proof_rate": 1.0,
        "unknown_rate": 0.0,
    }


def test_absent_denominator_is_not_zero_rate() -> None:
    result = summarise({"benchmarks": [_row("correct", (True,), ("proven",))]})
    assert result["property_metrics"] == {
        "valid_proof_coverage": 1.0,
        "invalid_disproof_coverage": None,
        "invalid_formal_mismatch_rate": None,
        "false_disproof_rate": 0.0,
        "false_proof_rate": None,
        "unknown_rate": 0.0,
    }


def test_missing_or_duplicate_cases_are_rejected() -> None:
    with pytest.raises(ValueError, match="No physical-verification"):
        summarise({"benchmarks": []})
    row = _row("same", (True,), ("proven",))
    with pytest.raises(ValueError, match="Duplicate"):
        summarise({"benchmarks": [row, row]})


def test_origin_counts_and_correlated_model_error() -> None:
    extra: dict[str, object] = {}
    record_outcomes(extra, (True, True, True), ("proven", "proven", "proven"))
    record_evidence_origins(extra, ("direct_equations", "by_construction", "gradient_derived"))
    extra["model_correct"] = False
    result = summarise(
        {
            "benchmarks": [
                {
                    "group": "physical-verification",
                    "fullname": "scaled",
                    "extra_info": extra,
                    "stats": {"median": 0.01},
                },
                _row("legacy", (True,), ("proven",)),
            ]
        }
    )
    assert result["model_counts"] == {"correct": 1, "correct_all_proven": 1, "incorrect": 1, "incorrect_all_proven": 1}
    evidence = result["evidence_metrics"]
    assert isinstance(evidence, dict)
    assert evidence["recorded_origin_count"] == 3  # noqa: PLR2004
    assert evidence["missing_origin_count"] == 1
    assert evidence["by_construction_share_of_recorded_proofs"] == 1 / 3
    assert evidence["gradient_derived_share_of_recorded_proofs"] == 1 / 3


def test_invalid_origin_metadata_rejected() -> None:
    extra: dict[str, object] = {}
    record_outcomes(extra, (True,), ("proven",))
    with pytest.raises(ValueError, match="recognised origin"):
        record_evidence_origins(extra, ("invalid",))
