"""Tests for evaluation assets and deterministic Review detection."""
from __future__ import annotations

import json
from pathlib import Path

from evaluation.run_offline_eval import evaluate_review_detection


def test_evaluation_assets_present() -> None:
    root = Path(__file__).resolve().parents[1]
    for name in (
        "tasks.json",
        "fixed_data_plan.json",
        "expected_data_metrics.json",
        "review_cases.json",
        "literature_labels.json",
    ):
        path = root / "evaluation" / name
        assert path.exists(), name
        assert json.loads(path.read_text(encoding="utf-8"))


def test_review_detection_evaluation() -> None:
    result = evaluate_review_detection()
    assert result["error_cases"] == 12
    assert result["detected_count"] == result["error_cases"]
    assert result["detection_rate"] == 1.0
    assert result["false_positive_count"] == 0
