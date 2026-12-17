"""Phase 4 end-to-end LangGraph workflow demo.

Run from the project root:
    ./.venv/bin/python scripts/run_phase4_demo.py

The workflow dynamically decides which agents to invoke. A data + literature
request exercises the full pathway:
  plan -> data analysis -> literature search -> review -> Markdown report.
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

from app.workflows import SCMASWorkflow  # noqa: E402

QUERY = (
    "Run QC, normalization, Leiden clustering, and T-cell marker analysis on "
    "the PBMC dataset, and check the literature for evidence that CD3D and "
    "CD3E are T-cell markers."
)


def main() -> None:
    dataset_path = ROOT / "data" / "raw" / "pbmc3k.h5ad"
    workflow = SCMASWorkflow()
    state = workflow.run(
        QUERY,
        dataset_uri=dataset_path,
        task_id="phase4_demo",
    )

    output_dir = ROOT / "data" / "processed" / "phase4"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "workflow_state.json").write_text(
        json.dumps(state, ensure_ascii=False, indent=2, default=str)
    )

    plan = state.get("workflow_plan") or {}
    review = state.get("review_result") or {}
    literature = state.get("literature_result") or {}
    analysis = state.get("analysis_result") or {}

    print("\n=== PHASE 4 RESULT ===")
    print("status:", state.get("status"))
    print("task type:", plan.get("task_type"))
    print("data analysis status:", analysis.get("status"))
    print("literature PMIDs:", literature.get("pmids"))
    print("literature evidence chunks:", len(literature.get("evidence", [])))
    print("review:", review.get("status"))
    print("retry_count:", state.get("retry_count"))
    print("report:", state.get("report_path"))
    print("errors:", state.get("errors"))

    report_path = state.get("report_path")
    if report_path and Path(report_path).exists():
        print("\n=== REPORT (first 120 lines) ===")
        lines = Path(report_path).read_text(encoding="utf-8").splitlines()
        print("\n".join(lines[:120]))


if __name__ == "__main__":
    main()
