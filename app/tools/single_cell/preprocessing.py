"""Preprocessing tools for single-cell AnnData objects.

The functions mutate the supplied AnnData in place and return a JSON-friendly
summary. Each call records its parameters and summary in provenance.
"""
from __future__ import annotations

import re
from typing import Any, Sequence

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData

from .provenance import record_step

DEFAULT_MITO_PATTERN = r"^MT-"


def detect_mito_genes(
    adata: AnnData,
    pattern: str = DEFAULT_MITO_PATTERN,
    case_sensitive: bool = False,
) -> list[str]:
    """Return var names matching a mitochondrial-gene naming pattern."""
    flags = 0 if case_sensitive else re.IGNORECASE
    rx = re.compile(pattern, flags)
    return [str(g) for g in adata.var_names if rx.search(str(g))]


def _describe_numeric(series: pd.Series) -> dict[str, Any]:
    s = pd.to_numeric(series, errors="coerce")
    if s.notna().any():
        return {
            "min": float(s.min()),
            "p05": float(s.quantile(0.05)),
            "median": float(s.median()),
            "p95": float(s.quantile(0.95)),
            "max": float(s.max()),
            "n_missing": int(series.isna().sum()),
        }
    return {
        "min": None,
        "p05": None,
        "median": None,
        "p95": None,
        "max": None,
        "n_missing": int(series.isna().sum()),
    }


def compute_qc_metrics(
    adata: AnnData,
    mito_pattern: str = DEFAULT_MITO_PATTERN,
    percent_top: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Compute per-cell and per-gene QC metrics in place.

    Adds ``n_genes_by_counts``, ``total_counts`` and (when mitochondrial genes
    are identifiable) ``pct_counts_mt`` to ``adata.obs``.
    """
    mito_genes = detect_mito_genes(adata, mito_pattern)
    adata.var["mt"] = adata.var_names.isin(mito_genes) if mito_genes else False

    if mito_genes:
        sc.pp.calculate_qc_metrics(
            adata,
            qc_vars=["mt"],
            percent_top=percent_top,
            log1p=False,
            out=False,
        )
    else:
        sc.pp.calculate_qc_metrics(
            adata,
            percent_top=percent_top,
            log1p=False,
            out=False,
        )
        adata.obs["pct_counts_mt"] = np.nan

    warning = (
        None
        if mito_genes
        else "No mitochondrial genes matched pattern; pct_counts_mt set to NaN."
    )
    summary: dict[str, Any] = {
        "n_obs": int(adata.n_obs),
        "n_vars": int(adata.n_vars),
        "mito_pattern": mito_pattern,
        "mito_genes_found": len(mito_genes),
        "has_mito": bool(mito_genes),
        "mito_gene_examples": mito_genes[:5],
        "metrics": {
            "n_genes_by_counts": _describe_numeric(adata.obs["n_genes_by_counts"]),
            "total_counts": _describe_numeric(adata.obs["total_counts"]),
            "pct_counts_mt": _describe_numeric(adata.obs["pct_counts_mt"]),
        },
        "warnings": [warning] if warning else [],
    }
    record_step(
        adata,
        "compute_qc_metrics",
        params={"mito_pattern": mito_pattern, "percent_top": percent_top},
        summary=summary,
    )
    return summary


def filter_cells_and_genes(
    adata: AnnData,
    *,
    min_genes: int | None = 200,
    min_cells: int | None = 3,
    max_genes: int | None = None,
    max_total_counts: int | None = None,
    max_pct_mt: float | None = None,
) -> dict[str, Any]:
    """Filter low-quality cells and rarely detected genes in place.

    Requires QC metrics from :func:`compute_qc_metrics` when the corresponding
    thresholds are supplied.
    """
    required: list[str] = []
    if min_genes is not None or max_genes is not None:
        required.append("n_genes_by_counts")
    if max_total_counts is not None:
        required.append("total_counts")
    if max_pct_mt is not None:
        required.append("pct_counts_mt")

    missing = [col for col in required if col not in adata.obs]
    if missing:
        raise ValueError(
            "Missing QC columns before filtering: "
            f"{missing}. Run compute_qc_metrics first."
        )
    if max_pct_mt is not None and adata.obs["pct_counts_mt"].isna().all():
        raise ValueError(
            "pct_counts_mt is unavailable (no mitochondrial genes detected); "
            "cannot filter by max_pct_mt."
        )

    n_obs_before = int(adata.n_obs)
    n_vars_before = int(adata.n_vars)

    keep = pd.Series(True, index=adata.obs_names)
    if min_genes is not None:
        keep &= adata.obs["n_genes_by_counts"] >= min_genes
    if max_genes is not None:
        keep &= adata.obs["n_genes_by_counts"] <= max_genes
    if max_total_counts is not None:
        keep &= adata.obs["total_counts"] <= max_total_counts
    if max_pct_mt is not None:
        keep &= adata.obs["pct_counts_mt"] <= max_pct_mt

    n_cells_removed = int((~keep).sum())
    if n_cells_removed:
        adata._inplace_subset_obs(keep.to_numpy())

    n_vars_before_gene_filter = int(adata.n_vars)
    if min_cells is not None:
        sc.pp.filter_genes(adata, min_cells=min_cells)
    n_vars_after_gene_filter = int(adata.n_vars)

    summary: dict[str, Any] = {
        "params": {
            "min_genes": min_genes,
            "min_cells": min_cells,
            "max_genes": max_genes,
            "max_total_counts": max_total_counts,
            "max_pct_mt": max_pct_mt,
        },
        "n_obs_before": n_obs_before,
        "n_obs_after": int(adata.n_obs),
        "n_obs_removed": n_obs_before - int(adata.n_obs),
        "n_vars_before": n_vars_before,
        "n_vars_before_gene_filter": n_vars_before_gene_filter,
        "n_vars_after": n_vars_after_gene_filter,
        "n_vars_removed": n_vars_before_gene_filter - n_vars_after_gene_filter,
    }
    record_step(
        adata,
        "filter_cells_and_genes",
        params=summary["params"],
        summary={
            "n_obs_before": summary["n_obs_before"],
            "n_obs_after": summary["n_obs_after"],
            "n_vars_before": summary["n_vars_before"],
            "n_vars_after": summary["n_vars_after"],
        },
    )
    return summary


def normalize_and_log(adata: AnnData, target_sum: float = 1e4) -> dict[str, Any]:
    """Normalize total counts per cell and apply log1p in place."""
    sc.pp.normalize_total(adata, target_sum=target_sum)
    sc.pp.log1p(adata)

    x = adata.X
    data = x.data if hasattr(x, "data") else np.asarray(x).reshape(-1)
    summary: dict[str, Any] = {
        "target_sum": float(target_sum),
        "n_obs": int(adata.n_obs),
        "n_vars": int(adata.n_vars),
        "x_max": float(np.max(data)) if data.size else None,
    }
    record_step(
        adata,
        "normalize_and_log",
        params={"target_sum": float(target_sum)},
        summary=summary,
    )
    return summary


def select_highly_variable_genes(
    adata: AnnData,
    n_top_genes: int = 2000,
    flavor: str = "seurat",
) -> dict[str, Any]:
    """Select highly variable genes and add ``adata.var['highly_variable']``."""
    if not (1 <= n_top_genes <= adata.n_vars):
        raise ValueError(
            f"n_top_genes must be between 1 and n_vars ({adata.n_vars}), "
            f"got {n_top_genes}."
        )
    sc.pp.highly_variable_genes(
        adata, n_top_genes=n_top_genes, flavor=flavor
    )
    hvg_mask = adata.var["highly_variable"].astype(bool)
    summary: dict[str, Any] = {
        "n_top_genes": int(n_top_genes),
        "flavor": flavor,
        "n_hvg": int(hvg_mask.sum()),
        "hvg_examples": [str(x) for x in adata.var_names[hvg_mask][:10]],
    }
    record_step(
        adata,
        "select_highly_variable_genes",
        params={"n_top_genes": int(n_top_genes), "flavor": flavor},
        summary=summary,
    )
    return summary
