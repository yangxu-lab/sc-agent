"""Tests for project-specific vs global DeepSeek key selection."""
from __future__ import annotations

import pytest

from app.llm import _get_api_key


def test_project_specific_key_used(monkeypatch) -> None:
    monkeypatch.setenv("SCMAS_DEEPSEEK_API_KEY", "project-test-key")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "other-project-key")
    assert _get_api_key() == "project-test-key"


def test_global_key_is_ignored_when_project_key_missing(
    monkeypatch,
) -> None:
    monkeypatch.delenv("SCMAS_DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "other-project-key")
    with pytest.raises(RuntimeError):
        _get_api_key()


def test_missing_project_key_raises(monkeypatch) -> None:
    monkeypatch.delenv("SCMAS_DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        _get_api_key()
