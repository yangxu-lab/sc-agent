"""Single/Dual/Multi-agent ablation runner for Phase 7.

Variants:
- single: one LLM planning call for data + literature; no Review.
- dual: LangGraph workflow with the shared router, data and literature agents,
  but no Review (`review_enabled=False`).
- multi: the full workflow including Review.

The runner records status, review issues, tool success rate, latency, and
LLM calls/token usage for the same fixed tasks.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

from app.metrics import TRACKER  # noqa: E402
from app.tools.literature import claim_is_supported  # noqa: E402
from app.workflows import SCMASWorkflow, SingleAgentWorkflow  # noqa: E402

EVAL_DIR = ROOT / "evaluation"
TASKS_PATH = EVAL_DIR / "tasks.json"
DEFAULT_RESULTS_DIR = EVAL_DIR / "results"
DEFAULT_VARIANTS = ["single", "dual", "multi"]


def _load_tasks() -> list[dict[str, Any]]:
    return json.loads(TASKS_PATH.read_text(encoding="utf-8"))


def _make_workflow(variant: str):
    if variant == "single":
        return SingleAgentWorkflow()
    if variant == "dual":
        return SCMASWorkflow(review_enabled=False)
    if variant == "multi":
        return SCMASWorkflow()
    raise ValueError(f"Unknown variant: {variant}")


def run_one(
    task: dict[str, Any],
    variant: str,
    run_stamp: str,
    repeat_index: int = 0,
) -> dict[str, Any]:
    dataset = task.get("dataset")
    dataset_path = ROOT / dataset if dataset else None
    if dataset_path is not None and not dataset_path.exists():
        return {
            "task_id": task["id"],
            "category": task.get("category"),
            "variant": variant,
            "status": "skipped_missing_dataset",
            "error": f"Dataset not found: {dataset_path}",
            "expected_status": task.get("expected_status", []),
            "expected_status_match": False,
            "expected_task_type": task.get("expected_task_type"),
            "expected_task_type_match": False,
            "run_task_id": None,
            "latency_s": 0.0,
            "llm": TRACKER.summary(),
        }

    suffix = f"_r{repeat_index}" if repeat_index else ""
    run_task_id = (
        f"ablation_{variant}_{task['id']}_{run_stamp}{suffix}"
    )
    workflow = _make_workflow(variant)
    TRACKER.reset()
    started = time.perf_counter()
    error: str | None = None
    state: dict[str, Any] = {}
    try:
        state = workflow.run(
            task["user_query"],
            dataset_uri=dataset_path,
            task_id=run_task_id,
        )
    except Exception as exc:  # noqa: BLE001 - recorded in results
        error = str(exc)
    latency = time.perf_counter() - started
    llm_summary = TRACKER.summary()

    status = state.get("status")
    workflow_plan = state.get("workflow_plan") or {}
    task_type = workflow_plan.get("task_type")
    review = state.get("review_result") or {}
    analysis = state.get("analysis_result") or {}
    literature = state.get("literature_result") or {}
    literature_claims = literature.get("claims") or []
    supported_claims = [
        claim
        for claim in literature_claims
        if claim_is_supported(
            claim, literature.get("evidence") or []
        )
    ]
    planned_steps = len(
        (analysis.get("plan") or {}).get("steps") or []
    )
    executed_steps = len(analysis.get("step_results") or [])
    tool_success_rate = (
        executed_steps / planned_steps if planned_steps else None
    )
    step_by_tool = {
        str(step.get("tool")): step
        for step in analysis.get("step_results") or []
        if isinstance(step, dict) and step.get("tool")
    }
    filter_step = step_by_tool.get("filter_cells_and_genes") or {}
    filter_params = filter_step.get("params") or {}
    filter_summary = filter_step.get("summary") or {}
    leiden_summary = (
        step_by_tool.get("run_leiden") or {}
    ).get("summary") or {}
    marker_summary = (
        step_by_tool.get("rank_markers") or {}
    ).get("summary") or {}
    expected_status = task.get("expected_status") or []
    expected_task_type = task.get("expected_task_type")

    return {
        "task_id": task["id"],
        "category": task.get("category"),
        "variant": variant,
        "run_task_id": run_task_id,
        "status": status,
        "expected_status": expected_status,
        "expected_status_match": (
            status in expected_status if expected_status else None
        ),
        "task_type": task_type,
        "expected_task_type": expected_task_type,
        "expected_task_type_match": (
            task_type == expected_task_type
            if expected_task_type
            else None
        ),
        "review_status": review.get("status"),
        "review_issue_count": len(review.get("issues") or []),
        "review_issues": [
            {
                "severity": issue.get("severity"),
                "category": issue.get("category"),
                "message": issue.get("message"),
            }
            for issue in review.get("issues") or []
        ],
        "analysis_status": analysis.get("status"),
        "planned_steps": planned_steps,
        "executed_steps": executed_steps,
        "tool_call_success_rate": tool_success_rate,
        "filter_max_pct_mt": filter_params.get("max_pct_mt"),
        "n_obs_after": filter_summary.get("n_obs_after"),
        "n_vars_after": filter_summary.get("n_vars_after"),
        "n_clusters": leiden_summary.get("n_clusters"),
        "marker_rows": marker_summary.get("n_rows"),
        "literature_pmid_count": len(literature.get("pmids") or []),
        "literature_pmids": literature.get("pmids") or [],
        "literature_retrieved_pmids": literature.get(
            "retrieved_pmids"
        )
        or [],
        "literature_retrieved_pmid_count": len(
            literature.get("retrieved_pmids") or []
        ),
        "literature_evidence_count": len(
            literature.get("evidence") or []
        ),
        "literature_claim_count": len(literature_claims),
        "literature_supported_claim_count": len(supported_claims),
        "literature_claim_support_rate": (
            len(supported_claims) / len(literature_claims)
            if literature_claims
            else None
        ),
        "latency_s": latency,
        "llm": llm_summary,
        "report_path": state.get("report_path"),
        "task_dir": state.get("task_dir"),
        "errors": state.get("errors") or [],
        "error": error,
    }


def _variant_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for variant in DEFAULT_VARIANTS:
        records = [row for row in rows if row.get("variant") == variant]
        if not records:
            continue
        status_counts = Counter(str(r.get("status")) for r in records)
        completed = (
            status_counts.get("completed", 0)
            + status_counts.get("completed_with_issues", 0)
        )
        tool_rates = [
            r["tool_call_success_rate"]
            for r in records
            if r.get("tool_call_success_rate") is not None
        ]
        expected_matches = [
            r.get("expected_status_match")
            for r in records
            if r.get("expected_status_match") is not None
        ]
        summary[variant] = {
            "runs": len(records),
            "status_counts": dict(status_counts),
            "completed_rate": completed / len(records),
            "expected_status_match_rate": (
                sum(1 for value in expected_matches if value)
                / len(expected_matches)
                if expected_matches
                else None
            ),
            "mean_latency_s": (
                sum(r.get("latency_s", 0.0) for r in records)
                / len(records)
            ),
            "total_llm_calls": sum(
                (r.get("llm") or {}).get("calls", 0)
                for r in records
            ),
            "total_tokens": sum(
                (r.get("llm") or {}).get("total_tokens", 0)
                for r in records
            ),
            "total_review_issues": sum(
                r.get("review_issue_count") or 0 for r in records
            ),
            "mean_tool_call_success_rate": (
                sum(tool_rates) / len(tool_rates)
                if tool_rates
                else None
            ),
        }
    return summary


def _markdown(result: dict[str, Any]) -> str:
    lines = [
        "# SC-MAS Phase 7 Multi-Agent Ablation",
        "",
        f"- Timestamp (UTC): `{result.get('timestamp')}`",
        f"- Tasks: {', '.join(result.get('tasks', []))}",
        f"- Variants: {', '.join(result.get('variants', []))}",
        "",
        "## Variant summary",
        "",
        "| Variant | Runs | Completed rate | Expected-status match | "
        "Review issues | Mean latency (s) | Total tokens | Total LLM calls |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for variant, summary in (result.get("summary") or {}).items():
        lines.append(
            f"| {variant} | {summary.get('runs')} | "
            f"{summary.get('completed_rate'):.3f} | "
            f"{summary.get('expected_status_match_rate')} | "
            f"{summary.get('total_review_issues')} | "
            f"{summary.get('mean_latency_s'):.2f} | "
            f"{summary.get('total_tokens')} | "
            f"{summary.get('total_llm_calls')} |"
        )
    lines.append("")
    lines.append("## Runs")
    lines.append("")
    lines.append(
        "| Task | Variant | Status | Review | Tool rate | Cells | "
        "Clusters | Markers | PMIDs | Latency (s) | Tokens | LLM calls |"
    )
    lines.append(
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    for row in result.get("runs", []):
        lines.append(
            f"| `{row.get('task_id')}` | {row.get('variant')} | "
            f"{row.get('status')} | {row.get('review_status')} | "
            f"{row.get('tool_call_success_rate')} | "
            f"{row.get('n_obs_after')} | {row.get('n_clusters')} | "
            f"{row.get('marker_rows')} | "
            f"{row.get('literature_pmid_count')} | "
            f"{row.get('latency_s', 0.0):.2f} | "
            f"{(row.get('llm') or {}).get('total_tokens', 0)} | "
            f"{(row.get('llm') or {}).get('calls', 0)} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tasks",
        default=None,
        help="Comma-separated task ids (default: all tasks).",
    )
    parser.add_argument(
        "--variants",
        default=",".join(DEFAULT_VARIANTS),
        help="Comma-separated variants: single,dual,multi.",
    )
    parser.add_argument(
        "--repeat", type=int, default=1,
        help="Repeat each task/variant N times.",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print selected tasks/variants and exit.",
    )
    parser.add_argument(
        "--results-dir", type=Path, default=DEFAULT_RESULTS_DIR
    )
    args = parser.parse_args()

    tasks = _load_tasks()
    if args.tasks:
        selected_ids = [
            item.strip()
            for item in args.tasks.split(",")
            if item.strip()
        ]
        tasks = [task for task in tasks if task["id"] in selected_ids]
    variants = [
        item.strip()
        for item in args.variants.split(",")
        if item.strip()
    ]
    for variant in variants:
        if variant not in DEFAULT_VARIANTS:
            raise SystemExit(f"Unknown variant: {variant}")

    if args.dry_run:
        print(
            json.dumps(
                {
                    "tasks": [task["id"] for task in tasks],
                    "variants": variants,
                    "repeat": args.repeat,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    rows: list[dict[str, Any]] = []
    for task in tasks:
        for variant in variants:
            for repeat_index in range(args.repeat):
                row = run_one(
                    task, variant, run_stamp, repeat_index
                )
                rows.append(row)
                print(
                    f"{task['id']} | {variant} | "
                    f"{row.get('status')} | "
                    f"{row.get('latency_s', 0.0):.2f}s",
                    flush=True,
                )

    result = {
        "timestamp": datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        ),
        "run_stamp": run_stamp,
        "tasks": [task["id"] for task in tasks],
        "variants": variants,
        "repeat": args.repeat,
        "runs": rows,
        "summary": _variant_summary(rows),
    }
    args.results_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.results_dir / f"ablation_{run_stamp}.json"
    md_path = args.results_dir / f"ablation_{run_stamp}.md"
    json_text = json.dumps(
        result, ensure_ascii=False, indent=2, default=str
    )
    markdown = _markdown(result)
    json_path.write_text(json_text, encoding="utf-8")
    md_path.write_text(markdown, encoding="utf-8")
    (args.results_dir / "ablation_latest.json").write_text(
        json_text, encoding="utf-8"
    )
    (args.results_dir / "ablation_latest.md").write_text(
        markdown, encoding="utf-8"
    )
    print(f"JSON: {json_path}")
    print(f"Markdown: {md_path}")


if __name__ == "__main__":
    main()
