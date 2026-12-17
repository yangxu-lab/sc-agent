"""Tests for standard report figure generation."""
from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from app.tools.single_cell import (
    compute_qc_metrics,
    normalize_and_log,
    rank_markers,
)
from app.tools.single_cell.figures import generate_standard_figures


def test_generate_standard_figures(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    X = rng.poisson(2.0, size=(30, 20)).astype(np.float32)
    var_names = ["MT-CO1"] + [f"G{i}" for i in range(1, 20)]
    adata = ad.AnnData(
        X=sp.csr_matrix(X),
        var=pd.DataFrame(index=var_names),
    )
    compute_qc_metrics(adata)
    normalize_and_log(adata, target_sum=1e4)
    adata.obs["leiden"] = pd.Categorical(["0"] * 15 + ["1"] * 15)
    adata.obsm["X_umap"] = rng.normal(size=(30, 2))
    rank_markers(adata, groupby="leiden", n_genes=5)

    processed = tmp_path / "processed.h5ad"
    adata.write_h5ad(processed)
    figures = generate_standard_figures(
        processed, tmp_path / "figures"
    )
    names = {figure.name for figure in figures}
    assert "qc_violin.png" in names
    assert "umap.png" in names
    assert "markers.png" in names
    assert all(figure.exists() for figure in figures)
