"""Offline (no-LLM) evaluation for SC-MAS Phase 7.

Metrics:
- numerical consistency against a fixed PBMC 3K reference plan;
- tool-call success rate;
- Review issue detection rate on constructed cases;
- clean-case false positives.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

from app.agents.data_analysis_agent import DataAnalysisAgent  # noqa: E402
from app.agents.review_agent import ReviewAgent  # noqa: E402
from app.agents.schemas import AnalysisPlan  # noqa: E402

EVAL_DIR = ROOT / "evaluation"
FIXED_PLAN_PATH = EVAL_DIR / "fixed_data_plan.json"
EXPECTED_METRICS_PATH = EVAL_DIR / "expected_data_metrics.json"
REVIEW_CASES_PATH = EVAL_DIR / "review_cases.json"
DEFAULT_DATASET = ROOT / "data" / "raw" / "pbmc3k.h5ad"
DEFAULT_ARTIFACT_DIR = (
    ROOT / "data" / "processed" / "phase7" / "data_consistency"
)
DEFAULT_RESULTS_DIR = EVAL_DIR / "results"


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_data_consistency(
    dataset_path: Path,
    artifact_dir: Path,
) -> dict[str, Any]:
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}. Download PBMC 3K "
            "(for example with sc.datasets.pbmc3k()) or use --skip-data."
        )
    plan = AnalysisPlan.model_validate(_load_json(FIXED_PLAN_PATH))
    expected_payload = _load_json(EXPECTED_METRICS_PATH)
    expected: dict[str, Any] = expected_payload.get("expected", {})

    result = DataAnalysisAgent().execute(
        plan, dataset_path, artifact_dir
    )
    step_by_tool = {
        step.tool: step
        for step in result.step_results
    }
    actual: dict[str, Any] = {}
    for key in expected:
        tool, _, field = key.partition(".")
        step = step_by_tool.get(tool)
        summary = step.summary if step is not None else {}
        actual[key] = summary.get(field)

    matches = {
        key: actual.get(key) == expected.get(key)
        for key in expected
    }
    matched = sum(1 for value in matches.values() if value)
    planned_steps = len(plan.steps)
    executed_steps = len(result.step_results)
    return {
        "dataset": str(dataset_path),
        "plan": str(FIXED_PLAN_PATH),
        "reference": expected_payload.get("description"),
        "status": result.status,
        "error": result.error,
        "planned_steps": planned_steps,
        "executed_steps": executed_steps,
        "tool_call_success_rate": (
            executed_steps / planned_steps if planned_steps else 0.0
        ),
        "expected": expected,
        "actual": actual,
        "matches": matches,
        "fields_checked": len(expected),
        "fields_matched": matched,
        "numerical_consistency": (
            matched / len(expected) if expected else 0.0
        ),
        "artifacts": result.artifacts,
    }


def evaluate_review_detection() -> dict[str, Any]:
    cases = _load_json(REVIEW_CASES_PATH)
    review_agent = ReviewAgent()
    rows: list[dict[str, Any]] = []
    error_cases = 0
    detected_count = 0
    clean_cases = 0
    false_positive_count = 0

    for case in cases:
        state = {
            "task_id": case.get("id"),
            "user_query": case.get("user_query", ""),
            "requires_data": bool(case.get("requires_data")),
            "requires_literature": bool(
                case.get("requires_literature")
            ),
            "data_schema": case.get("data_schema") or {},
            "analysis_result": case.get("analysis_result"),
            "literature_result": case.get("literature_result"),
        }
        review = review_agent.review(state)
        issues = [
            {
                "severity": issue.severity,
                "category": issue.category,
                "message": issue.message,
            }
            for issue in review.issues
        ]
        expected_category = case.get("expected_category")
        expected_severity = case.get("expected_severity")
        if expected_category:
            error_cases += 1
            category_detected = any(
                issue["category"] == expected_category
                for issue in issues
            )
            detected = any(
                issue["category"] == expected_category
                and issue["severity"] == expected_severity
                for issue in issues
            )
            if detected:
                detected_count += 1
        else:
            clean_cases += 1
            false_positive_count += len(issues)
            category_detected = None
            detected = len(issues) == 0

        rows.append(
            {
                "id": case.get("id"),
                "expected_category": expected_category,
                "expected_severity": expected_severity,
                "category_detected": category_detected,
                "detected": detected,
                "issue_count": len(issues),
                "review_status": review.status,
                "issues": issues,
            }
        )

    return {
        "cases": rows,
        "error_cases": error_cases,
        "detected_count": detected_count,
        "detection_rate": (
            detected_count / error_cases if error_cases else 0.0
        ),
        "clean_cases": clean_cases,
        "false_positive_count": false_positive_count,
    }


def _markdown(result: dict[str, Any]) -> str:
    data = result.get("data_consistency") or {}
    review = result.get("review_detection") or {}
    lines: list[str] = []
    lines.append("# SC-MAS Phase 7 Offline Evaluation")
    lines.append("")
    lines.append(f"- Timestamp (UTC): `{result.get('timestamp')}`")
    lines.append("")

    lines.append("## Data-analysis numerical consistency")
    lines.append("")
    if data:
        lines.append(
            f"- Status: `{data.get('status')}`; "
            f"planned steps: {data.get('planned_steps')}; "
            f"executed steps: {data.get('executed_steps')}"
        )
        lines.append(
            f"- Tool-call success rate: "
            f"{data.get('tool_call_success_rate'):.3f}"
        )
        lines.append(
            f"- Numerical consistency: "
            f"{data.get('fields_matched')}/{data.get('fields_checked')} "
            f"({data.get('numerical_consistency'):.3f})"
        )
        if data.get("error"):
            lines.append(f"- Error: {data.get('error')}")
        lines.append("")
        lines.append("| Metric | Expected | Actual | Match |")
        lines.append("|---|---:|---:|---|")
        expected = data.get("expected") or {}
        actual = data.get("actual") or {}
        matches = data.get("matches") or {}
        for key, expected_value in expected.items():
            lines.append(
                f"| `{key}` | {expected_value} | "
                f"{actual.get(key)} | {matches.get(key)} |"
            )
    else:
        lines.append("Skipped.")
    lines.append("")

    lines.append("## Review issue detection")
    lines.append("")
    if review:
        lines.append(
            f"- Detection rate: "
            f"{review.get('detected_count')}/{review.get('error_cases')} "
            f"({review.get('detection_rate'):.3f})"
        )
        lines.append(
            f"- Clean-case false positives: "
            f"{review.get('false_positive_count')} across "
            f"{review.get('clean_cases')} case(s)"
        )
        lines.append("")
        lines.append(
            "| Case | Expected | Detected | Issues |"
        )
        lines.append("|---|---|---|---|")
        for case in review.get("cases", []):
            expected_label = (
                f"{case.get('expected_category')} "
                f"({case.get('expected_severity')})"
                if case.get("expected_category")
                else "none (clean)"
            )
            issue_labels = ", ".join(
                f"{issue['category']}/{issue['severity']}"
                for issue in case.get("issues", [])
            )
            lines.append(
                f"| `{case.get('id')}` | {expected_label} | "
                f"{case.get('detected')} | {issue_labels or '(none)'} |"
            )
    else:
        lines.append("Skipped.")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", type=Path, default=DEFAULT_DATASET
    )
    parser.add_argument(
        "--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR
    )
    parser.add_argument(
        "--results-dir", type=Path, default=DEFAULT_RESULTS_DIR
    )
    parser.add_argument(
        "--skip-data",
        action="store_true",
        help="Skip the fixed-plan data consistency run.",
    )
    args = parser.parse_args()

    data_result: dict[str, Any] | None = None
    if not args.skip_data:
        data_result = evaluate_data_consistency(
            args.dataset, args.artifact_dir
        )
    review_result = evaluate_review_detection()

    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    result = {
        "timestamp": timestamp,
        "data_consistency": data_result,
        "review_detection": review_result,
        "summary": {
            "numerical_consistency": (
                data_result.get("numerical_consistency")
                if data_result
                else None
            ),
            "tool_call_success_rate": (
                data_result.get("tool_call_success_rate")
                if data_result
                else None
            ),
            "review_detection_rate": review_result.get(
                "detection_rate"
            ),
            "review_false_positives_clean": review_result.get(
                "false_positive_count"
            ),
        },
    }

    args.results_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.results_dir / f"offline_eval_{run_id}.json"
    md_path = args.results_dir / f"offline_eval_{run_id}.md"
    json_text = json.dumps(
        result, ensure_ascii=False, indent=2, default=str
    )
    markdown = _markdown(result)
    json_path.write_text(json_text, encoding="utf-8")
    md_path.write_text(markdown, encoding="utf-8")
    # Stable convenience copies for docs/README.
    (args.results_dir / "offline_eval_latest.json").write_text(
        json_text, encoding="utf-8"
    )
    (args.results_dir / "offline_eval_latest.md").write_text(
        markdown, encoding="utf-8"
    )

    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    print(f"JSON: {json_path}")
    print(f"Markdown: {md_path}")


if __name__ == "__main__":
    main()
