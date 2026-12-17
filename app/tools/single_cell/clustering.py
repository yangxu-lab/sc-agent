"""Dimensionality reduction and clustering tools for single-cell data."""
from __future__ import annotations

from typing import Any

import numpy as np
import scanpy as sc
from anndata import AnnData

from .provenance import record_step


def run_pca(
    adata: AnnData,
    *,
    n_comps: int = 50,
    use_highly_variable: bool = True,
    random_state: int = 0,
) -> dict[str, Any]:
    """Run PCA and store the embedding in ``adata.obsm['X_pca']``."""
    if n_comps < 1:
        raise ValueError(f"n_comps must be positive, got {n_comps}.")
    if use_highly_variable:
        if "highly_variable" not in adata.var:
            raise ValueError(
                "adata.var['highly_variable'] not found. Run "
                "select_highly_variable_genes first or set "
                "use_highly_variable=False."
            )
        mask = adata.var["highly_variable"].to_numpy(dtype=bool)
    else:
        mask = np.ones(adata.n_vars, dtype=bool)

    n_features = int(mask.sum())
    if n_comps > min(adata.n_obs, n_features):
        raise ValueError(
            f"n_comps={n_comps} exceeds min(n_obs, n_selected_vars)="
            f"{min(adata.n_obs, n_features)}."
        )

    sc.pp.pca(adata, n_comps=n_comps, mask=mask, rng=random_state)

    summary: dict[str, Any] = {
        "n_comps": int(n_comps),
        "use_highly_variable": bool(use_highly_variable),
        "n_vars_used": n_features,
        "obsm_key": "X_pca",
    }
    pca_uns = adata.uns.get("pca")
    if isinstance(pca_uns, dict) and "variance_ratio" in pca_uns:
        ratio = np.asarray(pca_uns["variance_ratio"])
        summary["variance_ratio_top5"] = [float(x) for x in ratio[:5]]
    record_step(
        adata,
        "run_pca",
        params={
            "n_comps": int(n_comps),
            "use_highly_variable": bool(use_highly_variable),
            "random_state": int(random_state),
        },
        summary=summary,
    )
    return summary


def run_neighbors(
    adata: AnnData,
    *,
    n_neighbors: int = 10,
    n_pcs: int | None = 40,
    random_state: int = 0,
) -> dict[str, Any]:
    """Build the kNN graph used for UMAP and Leiden clustering."""
    if "X_pca" not in adata.obsm:
        raise ValueError("adata.obsm['X_pca'] not found. Run run_pca first.")
    if n_pcs is not None and n_pcs > adata.obsm["X_pca"].shape[1]:
        raise ValueError(
            f"n_pcs={n_pcs} exceeds available PCs "
            f"({adata.obsm['X_pca'].shape[1]})."
        )
    sc.pp.neighbors(
        adata, n_neighbors=n_neighbors, n_pcs=n_pcs, rng=random_state
    )
    summary: dict[str, Any] = {
        "n_neighbors": int(n_neighbors),
        "n_pcs": None if n_pcs is None else int(n_pcs),
        "obsp_keys": list(adata.obsp.keys()),
    }
    record_step(
        adata,
        "run_neighbors",
        params={
            "n_neighbors": int(n_neighbors),
            "n_pcs": n_pcs,
            "random_state": int(random_state),
        },
        summary=summary,
    )
    return summary


def run_umap(
    adata: AnnData,
    *,
    min_dist: float = 0.5,
    random_state: int = 0,
) -> dict[str, Any]:
    """Compute UMAP coordinates from the neighbor graph."""
    if "connectivities" not in adata.obsp:
        raise ValueError(
            "adata.obsp['connectivities'] not found. Run run_neighbors first."
        )
    sc.tl.umap(adata, min_dist=min_dist, rng=random_state)
    summary: dict[str, Any] = {
        "min_dist": float(min_dist),
        "obsm_key": "X_umap",
        "n_obs": int(adata.n_obs),
    }
    record_step(
        adata,
        "run_umap",
        params={"min_dist": float(min_dist), "random_state": int(random_state)},
        summary=summary,
    )
    return summary


def run_leiden(
    adata: AnnData,
    *,
    resolution: float = 1.0,
    key_added: str = "leiden",
    random_state: int = 0,
) -> dict[str, Any]:
    """Run Leiden clustering and store labels in ``adata.obs[key_added]``."""
    if "connectivities" not in adata.obsp:
        raise ValueError(
            "adata.obsp['connectivities'] not found. Run run_neighbors first."
        )
    kwargs: dict[str, Any] = {}
    if key_added != "leiden":
        # key_added is the legacy API; the default key avoids the warning.
        kwargs["key_added"] = key_added
    sc.tl.leiden(
        adata,
        resolution=resolution,
        rng=random_state,
        flavor="igraph",
        n_iterations=2,
        **kwargs,
    )
    sizes = adata.obs[key_added].value_counts().sort_index()
    summary: dict[str, Any] = {
        "resolution": float(resolution),
        "key_added": key_added,
        "n_clusters": int(len(sizes)),
        "cluster_sizes": {str(k): int(v) for k, v in sizes.items()},
    }
    record_step(
        adata,
        "run_leiden",
        params={
            "resolution": float(resolution),
            "key_added": key_added,
            "random_state": int(random_state),
        },
        summary=summary,
    )
    return summary
