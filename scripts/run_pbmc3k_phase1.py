"""Phase 1 acceptance run on PBMC 3K.

Run from the project root:
    ./.venv/bin/python scripts/run_pbmc3k_phase1.py

Outputs go to data/processed/phase1/:
  - inspection.json
  - provenance.json
  - phase1_summary.json
  - leiden_markers_wilcoxon.csv
  - pbmc3k_processed.h5ad
  - figures/*.png
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import anndata as ad  # noqa: E402
import scanpy as sc  # noqa: E402

from app.tools.single_cell import (  # noqa: E402
    compute_qc_metrics,
    filter_cells_and_genes,
    get_history,
    inspect_adata,
    normalize_and_log,
    rank_markers,
    run_leiden,
    run_neighbors,
    run_pca,
    run_umap,
    select_highly_variable_genes,
)


def _dump_json(path: Path, obj: object) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def _save_current_figure(path: Path) -> None:
    plt.savefig(path, bbox_inches="tight")
    plt.close("all")


def main() -> None:
    input_path = ROOT / "data" / "raw" / "pbmc3k.h5ad"
    out_dir = ROOT / "data" / "processed" / "phase1"
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    print(f"Reading {input_path}...")
    adata = ad.read_h5ad(input_path)
    (out_dir / "inspection.json").write_text(
        json.dumps(inspect_adata(adata), indent=2, ensure_ascii=False)
    )

    qc_before = compute_qc_metrics(adata)
    sc.pl.violin(
        adata,
        keys=["n_genes_by_counts", "total_counts", "pct_counts_mt"],
        jitter=0.4,
        multi_panel=True,
        show=False,
    )
    _save_current_figure(fig_dir / "qc_violin_before_filter.png")

    filter_summary = filter_cells_and_genes(
        adata, min_genes=200, min_cells=3, max_pct_mt=5.0
    )
    qc_after = compute_qc_metrics(adata)
    sc.pl.violin(
        adata,
        keys=["n_genes_by_counts", "total_counts", "pct_counts_mt"],
        jitter=0.4,
        multi_panel=True,
        show=False,
    )
    _save_current_figure(fig_dir / "qc_violin_after_filter.png")

    norm = normalize_and_log(adata, target_sum=1e4)
    hvg = select_highly_variable_genes(adata, n_top_genes=2000, flavor="seurat")
    pca = run_pca(adata, n_comps=50, use_highly_variable=True, random_state=0)
    neighbors = run_neighbors(adata, n_neighbors=10, n_pcs=40, random_state=0)
    umap = run_umap(adata, min_dist=0.5, random_state=0)
    leiden = run_leiden(adata, resolution=1.0, random_state=0)

    sc.pl.umap(adata, color="leiden", show=False, legend_loc="on data")
    _save_current_figure(fig_dir / "umap_leiden.png")

    markers = rank_markers(
        adata,
        groupby="leiden",
        method="wilcoxon",
        n_genes=25,
        key_added="rank_genes_groups",
    )
    markers.to_csv(out_dir / "leiden_markers_wilcoxon.csv", index=False)

    sc.pl.rank_genes_groups(adata, n_genes=5, sharey=False, show=False)
    _save_current_figure(fig_dir / "leiden_markers_wilcoxon.png")

    adata.write_h5ad(out_dir / "pbmc3k_processed.h5ad", compression="gzip")
    _dump_json(out_dir / "provenance.json", get_history(adata))

    summary = {
        "input": str(input_path),
        "qc_before": qc_before,
        "filter": filter_summary,
        "qc_after": qc_after,
        "normalize": norm,
        "hvg": hvg,
        "pca": pca,
        "neighbors": neighbors,
        "umap": umap,
        "leiden": leiden,
        "n_marker_rows": int(len(markers)),
        "outputs": {
            "processed_h5ad": str(out_dir / "pbmc3k_processed.h5ad"),
        },
    }
    _dump_json(out_dir / "phase1_summary.json", summary)
    print(f"Done. Processed shape: {adata.shape}")
    print(f"Outputs in {out_dir}")


if __name__ == "__main__":
    main()
