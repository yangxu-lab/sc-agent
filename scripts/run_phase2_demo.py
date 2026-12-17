"""Phase 2 demo: natural language -> validated plan -> deterministic execution.

Run from the project root:
    ./.venv/bin/python scripts/run_phase2_demo.py

The LLM is used only for planning. All numeric results come from the
whitelisted single-cell tools in ``app/tools/single_cell``.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

import anndata as ad  # noqa: E402

from app.agents import DataAnalysisAgent  # noqa: E402
from app.tools.single_cell import inspect_adata  # noqa: E402

QUERY = (
    "Inspect the dataset for a quick quality overview, then run this standard "
    "PBMC workflow: compute QC metrics; filter cells with fewer than 200 "
    "detected genes or more than 5% mitochondrial reads, and filter genes "
    "detected in fewer than 3 cells; normalize to 10,000 counts per cell and "
    "log1p; select 2,000 highly variable genes; run PCA with 50 components; "
    "build a neighbor graph with 10 neighbors using 40 PCs; run UMAP; cluster "
    "with Leiden at resolution 1.0; and rank the top 25 Wilcoxon marker genes "
    "per cluster."
)


def main() -> None:
    dataset_path = ROOT / "data" / "raw" / "pbmc3k.h5ad"
    output_dir = ROOT / "data" / "processed" / "phase2"
    output_dir.mkdir(parents=True, exist_ok=True)

    adata = ad.read_h5ad(dataset_path)
    dataset_summary = inspect_adata(adata)
    (output_dir / "dataset_summary.json").write_text(
        json.dumps(dataset_summary, ensure_ascii=False, indent=2)
    )

    agent = DataAnalysisAgent()
    plan = agent.plan(QUERY, dataset_summary)
    print("=== PLAN ===")
    print(plan.model_dump_json(indent=2))

    result = agent.execute(
        plan, dataset_path, output_dir, dataset_summary=dataset_summary
    )
    print("\n=== RESULT ===")
    print("status:", result.status)
    if result.error:
        print("error:", result.error)
    for step in result.step_results:
        summary_preview = json.dumps(step.summary, ensure_ascii=False)
        print(f"- {step.tool}: {summary_preview[:300]}")
    print("artifacts:", result.artifacts)

    processed_path = output_dir / "processed.h5ad"
    if processed_path.exists():
        print("processed shape:", ad.read_h5ad(processed_path).shape)


if __name__ == "__main__":
    main()
