"""Phase 3B demo: hybrid retrieval over real PubMed evidence.

Run from the project root:
    ./.venv/bin/python scripts/run_phase3b_demo.py

Uses the Phase 3A query plan if present (to avoid another LLM call). Indexes
real PubMed evidence in Chroma with ONNX MiniLM embeddings + TF-IDF keyword
scores, then retrieves the top chunks for the same topic.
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

from app.agents import LiteratureAgent, LiteratureQueryPlan  # noqa: E402
from app.rag import HybridRetriever, get_embedder  # noqa: E402

DEFAULT_TOPIC = (
    "CD3D and CD3E as T-cell markers in PBMC single-cell RNA-seq"
)


def main() -> None:
    topic = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_TOPIC
    output_dir = ROOT / "data" / "processed" / "phase3b"
    output_dir.mkdir(parents=True, exist_ok=True)

    embedder = get_embedder(prefer_semantic=True)
    print("embedder:", embedder.name)

    retriever = HybridRetriever(
        embedder=embedder,
        persist_directory=ROOT / "data" / "cache" / "chroma",
        collection_name="scmas_evidence_phase3b",
        reset=True,
    )
    agent = LiteratureAgent(retriever=retriever)

    phase3_plan_path = ROOT / "data" / "processed" / "phase3" / "query_plan.json"
    if phase3_plan_path.exists():
        query_plan = LiteratureQueryPlan.model_validate_json(
            phase3_plan_path.read_text()
        )
    else:
        query_plan = agent.plan_query(topic)

    result = agent.search(
        topic,
        retmax=5,
        query_plan=query_plan,
        top_k=5,
    )
    (output_dir / "retrieval_result.json").write_text(
        result.model_dump_json(indent=2)
    )

    print("\n=== HYBRID RETRIEVAL ===")
    print("pmids:", result.pmids)
    print("indexed evidence:", retriever.count())
    print("returned:", len(result.evidence))
    for evidence in result.evidence:
        print(
            f"{evidence.retrieval_score:.3f} | {evidence.pmid} | "
            f"{evidence.source_type} | {evidence.title[:80]} | "
            f"{evidence.chunk_id}"
        )
    print("\nSaved:", output_dir)


if __name__ == "__main__":
    main()
