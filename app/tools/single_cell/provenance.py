"""Lightweight provenance helpers for SC-MAS single-cell tools.

The history is stored as a JSON string under ``adata.uns["scmas_history"]``.
A list of dicts directly in ``uns`` is not reliably round-tripped by h5ad.
"""
from __future__ import annotations

import importlib.metadata
import json
from datetime import datetime, timezone
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scipy

HISTORY_KEY = "scmas_history"


def _version(dist: str) -> str:
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def get_versions() -> dict[str, str]:
    """Return versions of the key components used by the tools."""
    return {
        "scanpy": _version("scanpy"),
        "anndata": _version("anndata"),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
    }


def get_history(adata: ad.AnnData) -> list[dict[str, Any]]:
    """Return the parsed provenance history for an AnnData object."""
    raw = adata.uns.get(HISTORY_KEY)
    if not raw:
        return []
    if isinstance(raw, str):
        try:
            history = json.loads(raw)
        except json.JSONDecodeError:
            return []
        return history if isinstance(history, list) else []
    if isinstance(raw, list):
        return list(raw)
    return []


def record_step(
    adata: ad.AnnData,
    step: str,
    params: dict[str, Any] | None = None,
    summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Append one provenance entry to *adata* and return it."""
    history = get_history(adata)
    entry = {
        "step": step,
        "params": params or {},
        "summary": summary or {},
        "versions": get_versions(),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    history.append(entry)
    adata.uns[HISTORY_KEY] = json.dumps(history, ensure_ascii=False, default=str)
    return entry
