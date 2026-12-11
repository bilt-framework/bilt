"""Regression checks for mode-separated paired research reporting."""

import pytest
from verification_report import compare, render_markdown


def _row(mode: str, status: str, latency: float, *, valid: bool = False) -> dict[str, object]:
    return {
        "group": "physical-verification",
        "fullname": f"case[incorrect-{mode}]",
        "stats": {"median": latency},
        "extra_info": {
            "verification_mode": mode,
            "property_truth": [valid],
            "property_status": [status],
            "model_correct": valid,
            "evidence_origins": ["direct_equations"],
            "searched_properties": int(mode == "search"),
            "examined_points": 2 if mode == "search" else 0,
            "rejected_witnesses": 0,
            "exhausted_searches": 0,
            "validated_witnesses": int(status == "disproven"),
        },
    }


def test_paired_report() -> None:
    result = compare({"benchmarks": [_row("proof", "different", 0.01), _row("search", "disproven", 0.02)]})
    assert result["paired_models"] == 1
    assert result["median_paired_runtime_ratio"] == 0.02 / 0.01
    assert result["modes"]["proof"]["property_metrics"]["invalid_disproof_coverage"] == 0
    assert result["modes"]["search"]["property_metrics"]["invalid_disproof_coverage"] == 1
    assert result["search_work"]["validated_witnesses"] == 1
    assert "0.0% | 100.0%" in render_markdown(result)


def test_incomplete_pair_rejected() -> None:
    with pytest.raises(ValueError, match="Incomplete"):
        compare({"benchmarks": [_row("proof", "different", 0.01)]})


def test_different_truth_rejected() -> None:
    with pytest.raises(ValueError, match="Ground truth"):
        compare({"benchmarks": [_row("proof", "different", 0.01), _row("search", "proven", 0.01, valid=True)]})


def test_duplicate_pair_rejected() -> None:
    row = _row("proof", "different", 0.01)
    with pytest.raises(ValueError, match="Duplicate"):
        compare({"benchmarks": [row, row]})
