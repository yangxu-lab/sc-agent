"""Unit tests for Phase 1 single-cell tools."""
from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

from app.tools.single_cell import (
    compute_qc_metrics,
    detect_mito_genes,
    filter_cells_and_genes,
    get_history,
    inspect_adata,
    inspect_h5ad,
    normalize_and_log,
    rank_markers,
    record_step,
    run_leiden,
    run_neighbors,
    run_pca,
    run_umap,
    select_highly_variable_genes,
)


def _counts() -> AnnData:
    X = np.array(
        [
            [1, 2, 0, 1],
            [0, 0, 5, 0],
            [2, 2, 2, 2],
        ],
        dtype=np.float32,
    )
    return AnnData(
        X=sp.csr_matrix(X),
        obs=pd.DataFrame(index=["c1", "c2", "c3"]),
        var=pd.DataFrame(index=["MT-CO1", "ACTB", "GAPDH", "MT-ND1"]),
    )


def _densify(x):
    return x.toarray() if sp.issparse(x) else np.asarray(x)


def _synthetic(n_obs: int = 40, n_vars: int = 60, seed: int = 0) -> AnnData:
    rng = np.random.default_rng(seed)
    X = rng.poisson(1.0, size=(n_obs, n_vars)).astype(np.float32)
    X[: n_obs // 2, :5] += rng.poisson(5.0, size=(n_obs // 2, 5))
    return AnnData(X=sp.csr_matrix(X))


def test_inspect_adata_reports_structure() -> None:
    info = inspect_adata(_counts())
    assert info["n_obs"] == 3
    assert info["n_vars"] == 4
    assert info["X"]["format"] == "csr_matrix"
    assert info["X"]["n_total"] == 12
    assert info["X"]["n_nonzero"] == 8
    assert info["obs_names_unique"] is True
    assert info["var_names_unique"] is True
    assert any("obs has no columns" in w for w in info["warnings"])


def test_inspect_adata_detects_duplicates_and_nan() -> None:
    a = AnnData(X=np.array([[1.0, np.nan], [2.0, 3.0]], dtype=float))
    a.var_names = ["A", "A"]
    info = inspect_adata(a)
    assert info["var_names_unique"] is False
    assert "duplicate var names" in info["warnings"]
    assert "X contains NaN values" in info["warnings"]


def test_detect_mito_genes() -> None:
    a = _counts()
    assert detect_mito_genes(a) == ["MT-CO1", "MT-ND1"]
    assert detect_mito_genes(a, pattern=r"^mt-", case_sensitive=False) == [
        "MT-CO1",
        "MT-ND1",
    ]


def test_compute_qc_metrics() -> None:
    a = _counts()
    summary = compute_qc_metrics(a)
    np.testing.assert_allclose(a.obs["n_genes_by_counts"], [3, 1, 4])
    np.testing.assert_allclose(a.obs["total_counts"], [4, 5, 8])
    np.testing.assert_allclose(a.obs["pct_counts_mt"], [50.0, 0.0, 50.0])
    assert summary["has_mito"] is True
    assert summary["mito_genes_found"] == 2
    assert a.var["mt"].tolist() == [True, False, False, True]


def test_compute_qc_metrics_without_mito() -> None:
    a = AnnData(
        X=sp.csr_matrix([[1.0, 2.0], [3.0, 4.0]]),
        var=pd.DataFrame(index=["ACTB", "GAPDH"]),
    )
    summary = compute_qc_metrics(a)
    assert summary["has_mito"] is False
    assert summary["mito_genes_found"] == 0
    assert a.obs["pct_counts_mt"].isna().all()
    assert summary["warnings"]


def test_filter_cells_and_genes() -> None:
    a = _counts()
    compute_qc_metrics(a)
    summary = filter_cells_and_genes(
        a, min_genes=2, min_cells=1, max_pct_mt=60
    )
    assert summary["n_obs_after"] == 2
    assert summary["n_vars_after"] == 4
    assert list(a.obs_names) == ["c1", "c3"]


def test_filter_requires_qc_metrics() -> None:
    with pytest.raises(ValueError, match="Missing QC columns"):
        filter_cells_and_genes(_counts(), min_genes=2)


def test_filter_max_pct_mt_without_mito_raises() -> None:
    a = AnnData(
        X=sp.csr_matrix([[1.0, 2.0], [3.0, 4.0]]),
        var=pd.DataFrame(index=["ACTB", "GAPDH"]),
    )
    compute_qc_metrics(a)
    with pytest.raises(ValueError, match="pct_counts_mt is unavailable"):
        filter_cells_and_genes(a, min_genes=1, min_cells=1, max_pct_mt=5)


def test_normalize_and_log() -> None:
    a = _counts()
    normalize_and_log(a, target_sum=1e4)
    X = _densify(a.X)
    np.testing.assert_allclose(
        np.expm1(X).sum(axis=1), [1e4, 1e4, 1e4], rtol=1e-5
    )
    assert X.min() >= 0


def test_select_highly_variable_genes() -> None:
    a = _synthetic(40, 60, seed=0)
    normalize_and_log(a, target_sum=1e4)
    summary = select_highly_variable_genes(a, n_top_genes=10)
    assert summary["n_hvg"] == 10
    assert a.var["highly_variable"].dtype == bool
    assert a.var["highly_variable"].sum() == 10


def test_clustering_steps() -> None:
    a = _synthetic(40, 30, seed=1)
    normalize_and_log(a, target_sum=1e4)
    select_highly_variable_genes(a, n_top_genes=10)
    run_pca(a, n_comps=5, use_highly_variable=True, random_state=0)
    assert "X_pca" in a.obsm
    assert a.obsm["X_pca"].shape == (40, 5)
    run_neighbors(a, n_neighbors=5, n_pcs=5, random_state=0)
    assert "connectivities" in a.obsp
    run_umap(a, random_state=0)
    assert "X_umap" in a.obsm
    summary = run_leiden(a, resolution=0.5, random_state=0)
    assert "leiden" in a.obs
    assert summary["n_clusters"] >= 1


def test_rank_markers() -> None:
    rng = np.random.default_rng(2)
    X = rng.poisson(1.0, size=(30, 20)).astype(np.float32)
    X[:15, 1] += 30
    X[15:, 0] += 30
    a = AnnData(X=sp.csr_matrix(X))
    a.obs["group"] = ["A"] * 15 + ["B"] * 15
    normalize_and_log(a, target_sum=1e4)
    markers = rank_markers(a, groupby="group", method="wilcoxon", n_genes=5)
    assert {"group", "names", "scores"}.issubset(markers.columns)
    top_a = markers[markers["group"] == "A"].sort_values(
        "scores", ascending=False
    ).iloc[0]
    top_b = markers[markers["group"] == "B"].sort_values(
        "scores", ascending=False
    ).iloc[0]
    assert top_a["names"] == a.var_names[1]
    assert top_b["names"] == a.var_names[0]


def test_provenance_roundtrip(tmp_path) -> None:
    a = _counts()
    record_step(a, "dummy", params={"x": 1}, summary={"y": 2})
    assert isinstance(a.uns["scmas_history"], str)
    assert get_history(a)[-1]["step"] == "dummy"

    path = tmp_path / "with_history.h5ad"
    a.write_h5ad(path)
    b = ad.read_h5ad(path)
    assert get_history(b)[-1]["step"] == "dummy"


def test_inspect_h5ad(tmp_path) -> None:
    a = _counts()
    path = tmp_path / "tiny.h5ad"
    a.write_h5ad(path)
    info = inspect_h5ad(path)
    assert info["path"].endswith("tiny.h5ad")
    assert info["n_obs"] == 3
