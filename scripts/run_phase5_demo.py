"""Phase 5 demo: regenerate a report with figures and refreshed review.

Loads the real Phase 4 workflow state (no new LLM/PubMed calls), reruns the
deterministic Review Agent with the Phase 5 checks, and regenerates the
Markdown report with figures, references, dataset SHA256, and provenance.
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

from app.agents import ReportGenerator, ReviewAgent  # noqa: E402


def main() -> None:
    state_path = ROOT / "data" / "processed" / "phase4" / "workflow_state.json"
    if not state_path.exists():
        raise FileNotFoundError(
            f"Phase 4 state not found: {state_path}. Run "
            "scripts/run_phase4_demo.py first."
        )
    state = json.loads(state_path.read_text(encoding="utf-8"))

    review = ReviewAgent().review(state)
    state["review_result"] = review.model_dump(mode="json")

    output_dir = ROOT / "data" / "processed" / "phase5"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "workflow_state.json").write_text(
        json.dumps(state, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    report_path = ReportGenerator().generate(state)

    print("=== PHASE 5 REVIEW ===")
    print("status:", review.status)
    print("summary:", review.summary)
    for issue in review.issues:
        print(f"- [{issue.severity}] {issue.category}: {issue.message}")

    print("\n=== REPORT ===")
    print(report_path)
    figure_dir = ROOT / "reports" / "figures" / str(state.get("task_id"))
    if figure_dir.exists():
        print("figures:")
        for figure in sorted(figure_dir.iterdir()):
            print("-", figure)


if __name__ == "__main__":
    main()
