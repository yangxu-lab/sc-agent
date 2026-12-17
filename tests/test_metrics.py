"""Tests for the lightweight LLM call tracker."""
from __future__ import annotations

from app.metrics import LLMCall, TRACKER


def test_llm_call_tracker_summary() -> None:
    TRACKER.reset()
    TRACKER.record(
        LLMCall(
            kind="json",
            model="model-a",
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            duration_s=0.5,
        )
    )
    TRACKER.record(
        LLMCall(
            kind="text",
            model="model-a",
            prompt_tokens=3,
            completion_tokens=2,
            total_tokens=5,
            duration_s=0.25,
        )
    )
    summary = TRACKER.summary()
    assert summary["calls"] == 2
    assert summary["prompt_tokens"] == 13
    assert summary["completion_tokens"] == 7
    assert summary["total_tokens"] == 20
    assert summary["by_model"]["model-a"]["calls"] == 2
    assert len(TRACKER.calls()) == 2
    TRACKER.reset()
    assert TRACKER.summary()["calls"] == 0
