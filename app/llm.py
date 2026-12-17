"""OpenAI-compatible LLM helpers for SC-MAS.

This is intentionally small and decoupled from the legacy PHA runtime. It reads
DeepSeek settings from the environment (see ``.env.example``) and supports a
JSON-mode call used by the planning layer.
"""
from __future__ import annotations

import os
import time

from dotenv import load_dotenv
from openai import OpenAI

from .metrics import LLMCall, TRACKER

load_dotenv()


def _get_api_key() -> str:
    """Return the SC-MAS project-specific DeepSeek key.

    SC-MAS intentionally does not fall back to a shell-wide
    ``DEEPSEEK_API_KEY``. That variable may belong to another project; using
    it here would make failures hard to diagnose and mix billing/quotas.
    The legacy PHA code can keep using ``DEEPSEEK_API_KEY`` independently.
    """
    api_key = os.getenv("SCMAS_DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError(
            "SCMAS_DEEPSEEK_API_KEY is not set. Add the SC-MAS project key to "
            "the project .env. The shell-wide DEEPSEEK_API_KEY is intentionally "
            "not used by SC-MAS."
        )
    return api_key


def _client() -> OpenAI:
    return OpenAI(
        api_key=_get_api_key(),
        base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
    )


def _usage_value(usage: object, key: str) -> int:
    if usage is None:
        return 0
    if isinstance(usage, dict):
        return int(usage.get(key, 0) or 0)
    return int(getattr(usage, key, 0) or 0)


def _record_usage(
    kind: str,
    requested_model: str,
    started: float,
    response: object,
) -> None:
    usage = getattr(response, "usage", None)
    model = getattr(response, "model", None) or requested_model
    TRACKER.record(
        LLMCall(
            kind=kind,
            model=str(model),
            prompt_tokens=_usage_value(usage, "prompt_tokens"),
            completion_tokens=_usage_value(usage, "completion_tokens"),
            total_tokens=_usage_value(usage, "total_tokens"),
            duration_s=time.perf_counter() - started,
        )
    )


def chat_json(
    system: str,
    user: str,
    *,
    model: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 4096,
) -> str:
    """Call the model and require a JSON object response."""
    client = _client()
    model_name = model or os.getenv("DEEPSEEK_MODEL", "deepseek-flash")
    started = time.perf_counter()
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        response_format={"type": "json_object"},
        temperature=temperature,
        max_tokens=max_tokens,
    )
    _record_usage("json", model_name, started, response)
    return response.choices[0].message.content or ""


def chat_text(
    system: str,
    user: str,
    *,
    model: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 2048,
) -> str:
    """Call the model and return plain text."""
    client = _client()
    model_name = model or os.getenv("DEEPSEEK_MODEL", "deepseek-flash")
    started = time.perf_counter()
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    _record_usage("text", model_name, started, response)
    return response.choices[0].message.content or ""
