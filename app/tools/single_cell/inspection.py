"""Inspection tools for single-cell AnnData objects.

These functions are read-only: they describe the object without changing it.
They return plain dictionaries so results can be placed in lightweight
workflow state later.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp


def _column_info(df: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {
            "name": str(col),
            "dtype": str(df[col].dtype),
            "n_missing": int(df[col].isna().sum()),
        }
        for col in df.columns
    ]


def _x_summary(X: Any) -> dict[str, Any]:
    if X is None:
        return {"present": False}

    total = int(X.shape[0] * X.shape[1])
    if sp.issparse(X):
        data = X.data
        n_nonzero = int(X.nnz)
        fmt = type(X).__name__
        stats_scope = "stored"
    else:
        arr = np.asarray(X)
        data = arr.reshape(-1)
        n_nonzero = int(np.count_nonzero(arr))
        fmt = "dense"
        stats_scope = "all"

    n_nan = (
        int(np.isnan(data).sum())
        if np.issubdtype(data.dtype, np.floating)
        else 0
    )
    if data.size:
        value_min = float(np.min(data))
        value_max = float(np.max(data))
    else:
        value_min = value_max = None

    return {
        "present": True,
        "format": fmt,
        "dtype": str(X.dtype),
        "n_total": total,
        "n_nonzero": n_nonzero,
        "sparsity": float(1.0 - n_nonzero / total) if total else None,
        "n_nan": n_nan,
        "stats_scope": stats_scope,
        "value_min": value_min,
        "value_max": value_max,
    }


def inspect_adata(adata: ad.AnnData, head: int = 5) -> dict[str, Any]:
    """Describe an AnnData object without modifying it.

    Returns a JSON-serializable summary of dimensions, matrix format,
    metadata columns, layers, embeddings, uns keys, and common warnings.
    """
    warnings: list[str] = []
    if adata.n_obs == 0:
        warnings.append("no observations (cells)")
    if adata.n_vars == 0:
        warnings.append("no variables (genes)")

    obs_unique = bool(adata.obs_names.is_unique)
    var_unique = bool(adata.var_names.is_unique)
    if not obs_unique:
        warnings.append("duplicate obs names")
    if not var_unique:
        warnings.append("duplicate var names")

    x_info = _x_summary(adata.X)
    if x_info.get("present") and x_info.get("n_nan", 0) > 0:
        warnings.append("X contains NaN values")
    if len(adata.obs.columns) == 0:
        warnings.append("obs has no columns")

    layers = [str(k) for k in adata.layers.keys() if k is not None]
    obsm = [str(k) for k in adata.obsm.keys()]
    uns = [str(k) for k in adata.uns.keys()]

    return {
        "n_obs": int(adata.n_obs),
        "n_vars": int(adata.n_vars),
        "obs_names_unique": obs_unique,
        "var_names_unique": var_unique,
        "obs_columns": _column_info(adata.obs),
        "var_columns": _column_info(adata.var),
        "X": x_info,
        "layers": layers,
        "obsm": obsm,
        "uns": uns,
        "has_raw": adata.raw is not None,
        "obs_names_head": [str(x) for x in adata.obs_names[:head]],
        "var_names_head": [str(x) for x in adata.var_names[:head]],
        "warnings": warnings,
    }


def inspect_h5ad(path: str | Path, head: int = 5) -> dict[str, Any]:
    """Read an .h5ad file and return :func:`inspect_adata` plus its path."""
    p = Path(path)
    adata = ad.read_h5ad(p)
    info = inspect_adata(adata, head=head)
    info["path"] = str(p)
    return info
