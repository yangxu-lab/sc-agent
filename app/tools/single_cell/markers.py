"""Marker-gene analysis tools for single-cell data."""
from __future__ import annotations

from typing import Any

import pandas as pd
import scanpy as sc
from anndata import AnnData

from .provenance import record_step


def _rank_genes_df(
    adata: AnnData,
    groupby: str,
    key_added: str,
) -> pd.DataFrame:
    try:
        return sc.get.rank_genes_groups_df(adata, group=None, key=key_added)
    except (KeyError, TypeError, ValueError):
        groups = [str(g) for g in adata.obs[groupby].cat.categories]
        parts: list[pd.DataFrame] = []
        for group in groups:
            part = sc.get.rank_genes_groups_df(adata, group=group, key=key_added)
            part.insert(0, "group", group)
            parts.append(part)
        return pd.concat(parts, ignore_index=True)


def rank_markers(
    adata: AnnData,
    *,
    groupby: str = "leiden",
    method: str = "wilcoxon",
    n_genes: int = 25,
    key_added: str = "rank_genes_groups",
) -> pd.DataFrame:
    """Rank marker genes for each group and return a long-form DataFrame.

    The table has columns such as ``group``, ``names``, ``scores``,
    ``logfoldchanges``, ``pvals`` and ``pvals_adj``.
    """
    if groupby not in adata.obs:
        raise ValueError(
            f"groupby column '{groupby}' not found in adata.obs. "
            f"Available: {list(adata.obs.columns)}"
        )
    sc.tl.rank_genes_groups(
        adata,
        groupby=groupby,
        method=method,
        n_genes=n_genes,
        key_added=key_added,
    )
    markers = _rank_genes_df(adata, groupby, key_added)

    top = (
        markers.sort_values(["group", "scores"], ascending=[True, False])
        .groupby("group", sort=False)
        .head(3)
    )
    top_markers = {
        str(group): sub["names"].astype(str).tolist()
        for group, sub in top.groupby("group", sort=False)
    }
    summary: dict[str, Any] = {
        "groupby": groupby,
        "method": method,
        "n_genes": int(n_genes),
        "key_added": key_added,
        "n_rows": int(len(markers)),
        "top_markers": top_markers,
    }
    record_step(
        adata,
        "rank_markers",
        params={
            "groupby": groupby,
            "method": method,
            "n_genes": int(n_genes),
            "key_added": key_added,
        },
        summary=summary,
    )
    return markers
