"""Standard report figures generated from a processed AnnData file."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault(
    "MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib")
)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import anndata as ad  # noqa: E402
import scanpy as sc  # noqa: E402


def generate_standard_figures(
    processed_h5ad: str | Path,
    output_dir: str | Path,
) -> list[Path]:
    """Create available QC / UMAP / marker figures and return their paths.

    Figures are skipped when the corresponding data are absent. Individual
    plot failures are contained so report generation can still continue.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    adata = ad.read_h5ad(processed_h5ad)
    figures: list[Path] = []

    qc_keys = [
        key
        for key in ("n_genes_by_counts", "total_counts", "pct_counts_mt")
        if key in adata.obs
    ]
    if qc_keys:
        try:
            sc.pl.violin(
                adata,
                keys=qc_keys,
                jitter=0.4,
                multi_panel=True,
                show=False,
            )
            qc_path = output_dir / "qc_violin.png"
            plt.savefig(qc_path, bbox_inches="tight")
            figures.append(qc_path)
        except Exception:  # noqa: BLE001 - optional figure
            pass
        finally:
            plt.close("all")

    if "X_umap" in adata.obsm:
        color = None
        if "leiden" in adata.obs:
            color = "leiden"
        elif "n_genes_by_counts" in adata.obs:
            color = "n_genes_by_counts"
        if color is not None:
            try:
                if color == "leiden":
                    sc.pl.umap(
                        adata,
                        color=color,
                        legend_loc="on data",
                        show=False,
                    )
                else:
                    sc.pl.umap(adata, color=color, show=False)
                umap_path = output_dir / "umap.png"
                plt.savefig(umap_path, bbox_inches="tight")
                figures.append(umap_path)
            except Exception:  # noqa: BLE001 - optional figure
                pass
            finally:
                plt.close("all")

    if "rank_genes_groups" in adata.uns:
        try:
            sc.pl.rank_genes_groups(
                adata, n_genes=5, sharey=False, show=False
            )
            markers_path = output_dir / "markers.png"
            plt.savefig(markers_path, bbox_inches="tight")
            figures.append(markers_path)
        except Exception:  # noqa: BLE001 - optional figure
            pass
        finally:
            plt.close("all")

    return figures
