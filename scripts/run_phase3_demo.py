"""Phase 3A demo: LLM plans a PubMed query, real NCBI records become evidence.

Run from the project root:
    ./.venv/bin/python scripts/run_phase3_demo.py [topic]

Optional environment variables:
    NCBI_EMAIL   recommended by NCBI for client identification
    NCBI_API_KEY optional; raises the NCBI rate limit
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

from app.agents import LiteratureAgent  # noqa: E402

DEFAULT_TOPIC = (
    "CD3D and CD3E as T-cell markers in PBMC single-cell RNA-seq"
)


def main() -> None:
    topic = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_TOPIC
    output_dir = ROOT / "data" / "processed" / "phase3"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not os.getenv("NCBI_EMAIL"):
        print(
            "Note: NCBI_EMAIL is not set. NCBI recommends identifying "
            "clients with an email."
        )

    agent = LiteratureAgent()
    query_plan = agent.plan_query(topic)
    (output_dir / "query_plan.json").write_text(
        query_plan.model_dump_json(indent=2)
    )

    print("=== TOPIC ===")
    print(topic)
    print("\n=== QUERY PLAN ===")
    print(query_plan.model_dump_json(indent=2))

    result = agent.search(topic, retmax=5, query_plan=query_plan)
    (output_dir / "literature_result.json").write_text(
        result.model_dump_json(indent=2)
    )

    print("\n=== RESULT ===")
    print("query:", result.query)
    print("total_count:", result.total_count)
    print("pmids:", result.pmids)
    print("evidence chunks:", len(result.evidence))
    for evidence in result.evidence[:10]:
        print(
            f"- {evidence.pmid} | {evidence.source_type} | "
            f"{evidence.title[:90]} | {evidence.chunk_id}"
        )
    print("\nSaved:", output_dir)


if __name__ == "__main__":
    main()
