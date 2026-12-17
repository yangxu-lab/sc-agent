"""LangGraph node functions for SC-MAS.

Nodes only exchange lightweight state: paths and JSON-serializable summaries.
AnnData objects remain inside the tools/agents and are never placed in state.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..agents.data_analysis_agent import DataAnalysisAgent
from ..agents.literature_agent import LiteratureAgent
from ..agents.report_generator import ReportGenerator
from ..agents.review_agent import ReviewAgent, ReviewIssue, ReviewResult
from ..tools.single_cell import inspect_h5ad
from .planner import WorkflowPlanner
from .state import WorkflowState


@dataclass
class WorkflowRuntime:
    planner: WorkflowPlanner
    data_agent: DataAnalysisAgent
    literature_agent: LiteratureAgent
    review_agent: ReviewAgent
    report_generator: ReportGenerator
    artifacts_root: Path
    reports_root: Path
    literature_retmax: int = 5
    literature_top_k: int = 5
    max_retries: int = 1
    review_enabled: bool = True


def _file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inspect_request(
    state: WorkflowState, runtime: WorkflowRuntime
) -> dict[str, Any]:
    user_query = str(state.get("user_query") or "").strip()
    if not user_query:
        return {"status": "blocked", "errors": ["user_query is empty."]}

    task_id = str(state.get("task_id") or "task")
    task_dir = Path(
        state.get("task_dir") or (runtime.artifacts_root / task_id)
    )
    task_dir.mkdir(parents=True, exist_ok=True)
    return {
        "task_dir": str(task_dir),
        "status": "running",
        "messages": [
            {"role": "system", "content": "Workflow started."}
        ],
    }


def inspect_dataset(
    state: WorkflowState, runtime: WorkflowRuntime
) -> dict[str, Any]:
    dataset_uri = state.get("dataset_uri")
    if not dataset_uri:
        return {
            "status": "blocked",
            "errors": ["No dataset_uri was provided."],
        }
    try:
        summary = inspect_h5ad(dataset_uri)
        summary["file_sha256"] = _file_sha256(dataset_uri)
        summary["file_size_bytes"] = Path(str(dataset_uri)).stat().st_size
    except Exception as exc:  # noqa: BLE001 - surfaced in state
        return {
            "status": "blocked",
            "errors": [f"Dataset inspection failed: {exc}"],
            "data_schema": {},
        }
    dataset_id = state.get("dataset_id") or Path(str(dataset_uri)).stem
    return {
        "data_schema": summary,
        "dataset_id": dataset_id,
        "status": "dataset_inspected",
        "messages": [
            {
                "role": "system",
                "content": (
                    f"Dataset inspected: {summary.get('n_obs')} cells x "
                    f"{summary.get('n_vars')} genes."
                ),
            }
        ],
    }


def plan_task(
    state: WorkflowState, runtime: WorkflowRuntime
) -> dict[str, Any]:
    user_query = str(state.get("user_query") or "")
    data_schema = state.get("data_schema") or {}
    dataset_available = bool(state.get("dataset_uri"))
    try:
        plan = runtime.planner.plan(
            user_query, data_schema, dataset_available=dataset_available
        )
    except Exception as exc:  # noqa: BLE001 - surfaced in state
        return {
            "status": "blocked",
            "errors": [f"Workflow planning failed: {exc}"],
            "requires_data": False,
            "requires_literature": False,
            "workflow_plan": None,
            "data_analysis_done": False,
            "literature_search_done": False,
        }

    missing = list(plan.missing_information)
    task_type = plan.task_type
    requires_data = task_type in {"data_only", "data_and_literature"}
    requires_literature = task_type in {"literature_only", "data_and_literature"}

    if requires_data and not dataset_available:
        task_type = "blocked"
        missing.append(
            "No dataset_uri was provided for the requested data analysis."
        )
    if requires_data and not plan.data_analysis_request:
        task_type = "blocked"
        missing.append(
            "The workflow planner did not produce data_analysis_request."
        )
    if requires_literature and not plan.literature_topic:
        task_type = "blocked"
        missing.append(
            "The workflow planner did not produce literature_topic."
        )

    if task_type != plan.task_type:
        plan = plan.model_copy(
            update={"task_type": task_type, "missing_information": missing}
        )

    if task_type == "blocked":
        error = "Workflow blocked"
        if plan.missing_information:
            error += ": " + "; ".join(plan.missing_information)
        else:
            error += "."
        return {
            "workflow_plan": plan.model_dump(mode="json"),
            "requires_data": False,
            "requires_literature": False,
            "status": "blocked",
            "errors": [error],
            "data_analysis_done": False,
            "literature_search_done": False,
        }

    return {
        "workflow_plan": plan.model_dump(mode="json"),
        "requires_data": requires_data,
        "requires_literature": requires_literature,
        "status": "planned",
        "data_analysis_done": False,
        "literature_search_done": False,
    }


def run_data_analysis(
    state: WorkflowState, runtime: WorkflowRuntime
) -> dict[str, Any]:
    plan = state.get("workflow_plan") or {}
    data_request = str(
        plan.get("data_analysis_request")
        or state.get("user_query")
        or ""
    )
    dataset_uri = state.get("dataset_uri")
    task_dir = state.get("task_dir")
    if not dataset_uri or not task_dir:
        return {
            "status": "data_analysis_failed",
            "errors": [
                "Data analysis skipped: missing dataset_uri or task_dir."
            ],
            "data_analysis_done": True,
            "analysis_result": None,
            "analysis_plan": None,
        }
    try:
        result = runtime.data_agent.analyze(
            data_request, dataset_uri, task_dir
        )
    except Exception as exc:  # noqa: BLE001 - surfaced in state
        return {
            "status": "data_analysis_failed",
            "errors": [f"Data analysis failed: {exc}"],
            "data_analysis_done": True,
            "analysis_result": None,
            "analysis_plan": None,
        }

    updates: dict[str, Any] = {
        "data_analysis_done": True,
        "analysis_result": result.model_dump(mode="json"),
        "analysis_plan": result.plan.model_dump(mode="json"),
        "status": (
            "data_analyzed" if result.status == "success"
            else "data_analysis_failed"
        ),
        "messages": [
            {
                "role": "system",
                "content": (
                    "Data analysis finished with status="
                    f"{result.status}."
                ),
            }
        ],
    }
    if result.status != "success":
        updates["errors"] = [f"Data analysis failed: {result.error}"]
    return updates


def run_literature_search(
    state: WorkflowState, runtime: WorkflowRuntime
) -> dict[str, Any]:
    plan = state.get("workflow_plan") or {}
    topic = str(
        plan.get("literature_topic") or state.get("user_query") or ""
    )
    if not topic:
        return {
            "status": "literature_failed",
            "errors": ["Literature search skipped: no topic."],
            "literature_search_done": True,
        }
    try:
        result = runtime.literature_agent.search(
            topic,
            retmax=runtime.literature_retmax,
            top_k=runtime.literature_top_k,
        )
    except Exception as exc:  # noqa: BLE001 - surfaced in state
        return {
            "status": "literature_failed",
            "errors": [f"Literature search failed: {exc}"],
            "literature_search_done": True,
        }
    return {
        "literature_result": result.model_dump(mode="json"),
        "literature_search_done": True,
        "status": (
            "literature_retrieved"
            if result.evidence
            else "literature_empty"
        ),
        "messages": [
            {
                "role": "system",
                "content": (
                    "Literature search finished with "
                    f"{len(result.evidence)} evidence chunks."
                ),
            }
        ],
    }


def review_results(
    state: WorkflowState, runtime: WorkflowRuntime
) -> dict[str, Any]:
    try:
        review = runtime.review_agent.review(state)
    except Exception as exc:  # noqa: BLE001 - surfaced in state
        review = ReviewResult(
            status="blocked",
            issues=[
                ReviewIssue(
                    severity="error",
                    category="review",
                    message=f"Review agent failed: {exc}",
                )
            ],
            summary="Review could not be completed.",
            revision_target="none",
        )
    return {
        "review_result": review.model_dump(mode="json"),
        "status": f"review_{review.status}",
    }


def revise_or_retry(
    state: WorkflowState, runtime: WorkflowRuntime
) -> dict[str, Any]:
    review = state.get("review_result") or {}
    target = str(review.get("revision_target") or "none")
    retry_count = int(state.get("retry_count", 0)) + 1
    updates: dict[str, Any] = {
        "retry_count": retry_count,
        "status": "revising",
        "messages": [
            {
                "role": "system",
                "content": (
                    f"Revision requested (target={target}); "
                    f"retry {retry_count}."
                ),
            }
        ],
    }
    if target in {"data", "both"}:
        updates.update(
            {
                "data_analysis_done": False,
                "analysis_result": None,
                "analysis_plan": None,
            }
        )
    if target in {"literature", "both"}:
        updates.update(
            {
                "literature_search_done": False,
                "literature_result": None,
            }
        )
    return updates


def generate_report(
    state: WorkflowState, runtime: WorkflowRuntime
) -> dict[str, Any]:
    plan = state.get("workflow_plan") or {}
    review = state.get("review_result") or {}
    if not review and not runtime.review_enabled:
        review = {
            "status": "not_run",
            "issues": [],
            "summary": "Dual-agent variant: the Review agent was not run.",
            "revision_target": "none",
        }
    if (
        not plan
        or plan.get("task_type") == "blocked"
        or review.get("status") == "blocked"
    ):
        final_status = "blocked"
    elif review.get("status") == "needs_revision":
        final_status = "completed_with_issues"
    else:
        final_status = "completed"

    report_state = dict(state)
    report_state["status"] = final_status
    report_state["review_result"] = review
    path = runtime.report_generator.generate(report_state)
    updates: dict[str, Any] = {
        "report_path": str(path),
        "status": final_status,
        "messages": [
            {"role": "system", "content": f"Report written: {path}"}
        ],
    }
    if not state.get("review_result") and not runtime.review_enabled:
        updates["review_result"] = review
    return updates
