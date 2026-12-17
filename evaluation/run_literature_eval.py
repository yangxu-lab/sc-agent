"""Known-item literature retrieval evaluation (Recall@5).

This is a small, hand-labeled set of topics derived from paper titles. It is a
preliminary evaluation, not a broad systematic review of retrieval quality.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

from app.agents.literature_agent import LiteratureAgent  # noqa: E402
from app.metrics import TRACKER  # noqa: E402
from app.tools.literature import claim_is_supported  # noqa: E402

EVAL_DIR = ROOT / "evaluation"
LABELS_PATH = EVAL_DIR / "literature_labels.json"
DEFAULT_RESULTS_DIR = EVAL_DIR / "results"


def evaluate(limit: int | None = None) -> dict[str, Any]:
    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    if limit is not None:
        labels = labels[:limit]
    agent = LiteratureAgent()
    rows: list[dict[str, Any]] = []

    for label in labels:
        targets = [str(p) for p in label.get("relevant_pmids", [])]
        TRACKER.reset()
        started = time.perf_counter()
        try:
            result = agent.search(
                label["topic"], retmax=5, top_k=5
            )
            latency = time.perf_counter() - started
            retrieved = [
                str(p)
                for p in (result.retrieved_pmids or result.pmids)
            ][:5]
            selected = [str(p) for p in result.pmids]
            hits = [p for p in targets if p in retrieved]
            recall = len(hits) / len(targets) if targets else None
            supported_claims = [
                claim
                for claim in result.claims
                if claim_is_supported(claim, result.evidence)
            ]
            rows.append(
                {
                    "id": label.get("id"),
                    "topic": label["topic"],
                    "expected_pmids": targets,
                    "retrieved_pmids": retrieved,
                    "selected_pmids": selected,
                    "hits": hits,
                    "recall_at_5": recall,
                    "total_count": result.total_count,
                    "query": result.query,
                    "query_rationale": result.rationale,
                    "keywords": result.keywords,
                    "evidence_count": len(result.evidence),
                    "claim_count": len(result.claims),
                    "supported_claim_count": len(supported_claims),
                    "claim_support_rate": (
                        len(supported_claims) / len(result.claims)
                        if result.claims
                        else None
                    ),
                    "evidence_preview": [
                        {
                            "pmid": item.pmid,
                            "title": item.title,
                            "chunk_id": item.chunk_id,
                        }
                        for item in result.evidence[:10]
                    ],
                    "latency_s": latency,
                    "llm": TRACKER.summary(),
                    "error": None,
                }
            )
        except Exception as exc:  # noqa: BLE001 - recorded in results
            rows.append(
                {
                    "id": label.get("id"),
                    "topic": label["topic"],
                    "expected_pmids": targets,
                    "retrieved_pmids": [],
                    "selected_pmids": [],
                    "hits": [],
                    "recall_at_5": None,
                    "claim_count": 0,
                    "supported_claim_count": 0,
                    "claim_support_rate": None,
                    "latency_s": time.perf_counter() - started,
                    "llm": TRACKER.summary(),
                    "error": str(exc),
                }
            )

    recalls = [
        row["recall_at_5"]
        for row in rows
        if row.get("recall_at_5") is not None
    ]
    total_claims = sum(row.get("claim_count", 0) for row in rows)
    total_supported = sum(
        row.get("supported_claim_count", 0) for row in rows
    )
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        ),
        "description": (
            "Known-item literature retrieval evaluation; topics are derived "
            "from paper titles and expected PMIDs are the target papers. "
            "Recall@5 uses the raw PubMed top-5 retrieved PMIDs; selected "
            "PMIDs are the evidence-backed subset after reranking. Claims are "
            "deterministic verbatim extracts from evidence chunks."
        ),
        "queries": rows,
        "mean_recall_at_5": (
            sum(recalls) / len(recalls) if recalls else 0.0
        ),
        "claim_count": total_claims,
        "supported_claim_count": total_supported,
        "claim_support_rate": (
            total_supported / total_claims if total_claims else None
        ),
    }


def _markdown(result: dict[str, Any]) -> str:
    lines = [
        "# SC-MAS Phase 7 Literature Evaluation",
        "",
        f"- Timestamp (UTC): `{result.get('timestamp')}`",
        f"- Mean Recall@5: "
        f"{result.get('mean_recall_at_5', 0.0):.3f}",
        f"- Claim support (verbatim extracts): "
        f"{result.get('supported_claim_count')}/"
        f"{result.get('claim_count')} "
        f"({result.get('claim_support_rate')})",
        "",
        "| Query | Expected PMIDs | Retrieved PMIDs | Recall@5 | "
        "Evidence | Claims | Supported | Latency (s) |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in result.get("queries", []):
        lines.append(
            f"| `{row.get('id')}` | "
            f"{', '.join(row.get('expected_pmids', []))} | "
            f"{', '.join(row.get('retrieved_pmids', []))} | "
            f"{row.get('recall_at_5')} | "
            f"{row.get('evidence_count', 0)} | "
            f"{row.get('claim_count', 0)} | "
            f"{row.get('supported_claim_count', 0)} | "
            f"{row.get('latency_s', 0.0):.2f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Only evaluate the first N labels.",
    )
    parser.add_argument(
        "--results-dir", type=Path, default=DEFAULT_RESULTS_DIR
    )
    args = parser.parse_args()

    result = evaluate(limit=args.limit)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    args.results_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.results_dir / f"literature_eval_{run_id}.json"
    md_path = args.results_dir / f"literature_eval_{run_id}.md"
    json_text = json.dumps(
        result, ensure_ascii=False, indent=2, default=str
    )
    markdown = _markdown(result)
    json_path.write_text(json_text, encoding="utf-8")
    md_path.write_text(markdown, encoding="utf-8")
    (args.results_dir / "literature_eval_latest.json").write_text(
        json_text, encoding="utf-8"
    )
    (args.results_dir / "literature_eval_latest.md").write_text(
        markdown, encoding="utf-8"
    )
    print(f"Mean Recall@5: {result['mean_recall_at_5']:.3f}")
    print(f"JSON: {json_path}")
    print(f"Markdown: {md_path}")


if __name__ == "__main__":
    main()
