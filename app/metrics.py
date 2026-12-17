"""Lightweight LLM call/token tracking for evaluation."""
from __future__ import annotations

import threading
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class LLMCall:
    kind: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    duration_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LLMCallTracker:
    """Thread-safe in-process recorder for LLM calls."""

    def __init__(self) -> None:
        self._calls: list[LLMCall] = []
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self._calls.clear()

    def record(self, call: LLMCall) -> None:
        with self._lock:
            self._calls.append(call)

    def calls(self) -> list[LLMCall]:
        with self._lock:
            return list(self._calls)

    def summary(self) -> dict[str, Any]:
        calls = self.calls()
        by_model: dict[str, dict[str, Any]] = {}
        for call in calls:
            entry = by_model.setdefault(
                call.model,
                {
                    "calls": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "duration_s": 0.0,
                },
            )
            entry["calls"] += 1
            entry["prompt_tokens"] += call.prompt_tokens
            entry["completion_tokens"] += call.completion_tokens
            entry["total_tokens"] += call.total_tokens
            entry["duration_s"] += call.duration_s
        return {
            "calls": len(calls),
            "prompt_tokens": sum(c.prompt_tokens for c in calls),
            "completion_tokens": sum(c.completion_tokens for c in calls),
            "total_tokens": sum(c.total_tokens for c in calls),
            "duration_s": sum(c.duration_s for c in calls),
            "by_model": by_model,
        }


TRACKER = LLMCallTracker()
