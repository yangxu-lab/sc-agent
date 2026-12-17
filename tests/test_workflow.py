"""Workflow tests with fake agents (no live LLM or PubMed calls)."""
from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import scipy.sparse as sp

from app.agents import (
    LiteratureResult,
    ReportGenerator,
    ReviewAgent,
    ReviewIssue,
    ReviewResult,
)
from app.agents.schemas import (
    AnalysisPlan,
    AnalysisResult,
    PlanStep,
    ToolStepResult,
)
from app.tools.literature import Evidence, EvidenceClaim
from app.workflows import (
    SCMASWorkflow,
    WorkflowPlan,
    WorkflowPlanner,
)


def _tiny_dataset(tmp_path: Path) -> Path:
    adata = ad.AnnData(
        X=sp.csr_matrix(np.ones((4, 3), dtype=np.float32))
    )
    path = tmp_path / "tiny.h5ad"
    adata.write_h5ad(path)
    return path


class FakeWorkflowPlanner:
    def __init__(self, plan: WorkflowPlan):
        self.plan_obj = plan
        self.calls: list[tuple[str, bool]] = []

    def plan(self, user_query, dataset_summary, *, dataset_available=False):
        self.calls.append((user_query, dataset_available))
        return self.plan_obj


class FakeDataAgent:
    def __init__(self):
        self.calls: list[tuple[str, str, str]] = []

    def analyze(self, query, dataset_uri, task_dir):
        self.calls.append((query, str(dataset_uri), str(task_dir)))
        plan = AnalysisPlan(
            goal="fake analysis",
            steps=[PlanStep(tool="inspect_dataset", params={})],
        )
        step = ToolStepResult(
            tool="inspect_dataset",
            params={},
            summary={"n_obs": 4, "n_vars": 3},
            artifacts=[],
        )
        return AnalysisResult(
            status="success",
            dataset_path=str(dataset_uri),
            plan=plan,
            step_results=[step],
            artifacts=["provenance.json"],
        )


class FakeLiteratureAgent:
    def __init__(self):
        self.calls: list[tuple[str, int, int]] = []

    def search(self, topic, *, retmax=5, top_k=5):
        self.calls.append((topic, retmax, top_k))
        evidence = Evidence(
            pmid="123",
            title="T-cell marker paper",
            year=2024,
            source_type="abstract",
            chunk_id="123:abstract:0",
            text="CD3D and CD3E are T-cell markers.",
        )
        return LiteratureResult(
            topic=topic,
            query="CD3D AND single-cell",
            pmids=["123"],
            evidence=[evidence],
            claims=[
                EvidenceClaim(
                    text="CD3D and CD3E are T-cell markers.",
                    pmid="123",
                    chunk_id="123:abstract:0",
                    title="T-cell marker paper",
                    year=2024,
                )
            ],
            total_count=1,
            query_translation="CD3D AND single-cell",
        )


class ScriptedReviewAgent:
    def __init__(self, results: list[ReviewResult]):
        self.results = list(results)
        self.calls = 0

    def review(self, state):
        self.calls += 1
        if self.results:
            return self.results.pop(0)
        return ReviewResult(status="passed", revision_target="none")


def _build_workflow(
    tmp_path: Path,
    plan: WorkflowPlan,
    *,
    review_agent=None,
    max_retries: int = 1,
    review_enabled: bool = True,
):
    data_agent = FakeDataAgent()
    literature_agent = FakeLiteratureAgent()
    workflow = SCMASWorkflow(
        workflow_planner=FakeWorkflowPlanner(plan),
        data_agent=data_agent,
        literature_agent=literature_agent,
        review_agent=review_agent or ReviewAgent(),
        report_generator=ReportGenerator(tmp_path / "reports"),
        artifacts_root=tmp_path / "artifacts",
        reports_root=tmp_path / "reports",
        max_retries=max_retries,
        review_enabled=review_enabled,
    )
    return workflow, data_agent, literature_agent


def test_data_only_skips_literature(tmp_path: Path) -> None:
    dataset = _tiny_dataset(tmp_path)
    workflow, data_agent, literature_agent = _build_workflow(
        tmp_path,
        WorkflowPlan(
            task_type="data_only",
            data_analysis_request="Run QC and cluster the cells.",
        ),
    )
    state = workflow.run(
        "Run QC and cluster the cells.",
        dataset_uri=dataset,
        task_id="data_only",
    )
    assert state["status"] == "completed"
    assert len(data_agent.calls) == 1
    assert len(literature_agent.calls) == 0
    assert state["literature_result"] is None
    assert state["review_result"]["status"] == "passed"
    assert Path(state["report_path"]).exists()
    assert "adata" not in state
    assert isinstance(state["analysis_result"], dict)
    assert len(state["data_schema"].get("file_sha256", "")) == 64
    assert (Path(state["task_dir"]) / "workflow_state.json").exists()


def test_literature_only_skips_data(tmp_path: Path) -> None:
    workflow, data_agent, literature_agent = _build_workflow(
        tmp_path,
        WorkflowPlan(
            task_type="literature_only",
            literature_topic="CD3D T-cell marker",
        ),
    )
    state = workflow.run(
        "What does the literature say about CD3D?",
        task_id="literature_only",
    )
    assert state["status"] == "completed"
    assert len(data_agent.calls) == 0
    assert len(literature_agent.calls) == 1
    assert state["review_result"]["status"] == "passed"


def test_data_and_literature_runs_both(tmp_path: Path) -> None:
    dataset = _tiny_dataset(tmp_path)
    workflow, data_agent, literature_agent = _build_workflow(
        tmp_path,
        WorkflowPlan(
            task_type="data_and_literature",
            data_analysis_request="Run QC.",
            literature_topic="CD3D T-cell marker",
        ),
    )
    state = workflow.run(
        "Run QC and check the literature about CD3D.",
        dataset_uri=dataset,
        task_id="both",
    )
    assert state["status"] == "completed"
    assert len(data_agent.calls) == 1
    assert len(literature_agent.calls) == 1
    assert state["review_result"]["status"] == "passed"


def test_dual_variant_skips_review(tmp_path: Path) -> None:
    dataset = _tiny_dataset(tmp_path)
    scripted = ScriptedReviewAgent(
        [
            ReviewResult(
                status="blocked",
                issues=[
                    ReviewIssue(
                        severity="error",
                        category="review",
                        message="Review should not run in the dual variant.",
                    )
                ],
                revision_target="none",
            )
        ]
    )
    workflow, data_agent, literature_agent = _build_workflow(
        tmp_path,
        WorkflowPlan(
            task_type="data_and_literature",
            data_analysis_request="Run QC.",
            literature_topic="CD3D T-cell marker",
        ),
        review_agent=scripted,
        review_enabled=False,
    )
    state = workflow.run(
        "Run QC and check the literature about CD3D.",
        dataset_uri=dataset,
        task_id="dual",
    )
    assert state["status"] == "completed"
    assert state["review_result"]["status"] == "not_run"
    assert scripted.calls == 0
    assert len(data_agent.calls) == 1
    assert len(literature_agent.calls) == 1
    assert Path(state["report_path"]).exists()


def test_missing_dataset_blocks_data_task(tmp_path: Path) -> None:
    workflow, data_agent, literature_agent = _build_workflow(
        tmp_path,
        WorkflowPlan(
            task_type="data_only",
            data_analysis_request="Run QC.",
        ),
    )
    state = workflow.run("Run QC.", task_id="blocked")
    assert state["status"] == "blocked"
    assert len(data_agent.calls) == 0
    assert len(literature_agent.calls) == 0
    assert state["requires_data"] is False
    assert Path(state["report_path"]).exists()


def test_review_retry_reruns_data(tmp_path: Path) -> None:
    dataset = _tiny_dataset(tmp_path)
    scripted = ScriptedReviewAgent(
        [
            ReviewResult(
                status="needs_revision",
                issues=[
                    ReviewIssue(
                        severity="error",
                        category="data",
                        message="needs rerun",
                    )
                ],
                revision_target="data",
            ),
            ReviewResult(status="passed", revision_target="none"),
        ]
    )
    workflow, data_agent, _ = _build_workflow(
        tmp_path,
        WorkflowPlan(
            task_type="data_only",
            data_analysis_request="Run QC.",
        ),
        review_agent=scripted,
        max_retries=1,
    )
    state = workflow.run(
        "Run QC.", dataset_uri=dataset, task_id="retry"
    )
    assert state["status"] == "completed"
    assert len(data_agent.calls) == 2
    assert state["retry_count"] == 1
    assert scripted.calls == 2


def test_retry_budget_is_bounded(tmp_path: Path) -> None:
    dataset = _tiny_dataset(tmp_path)
    need_revision = ReviewResult(
        status="needs_revision",
        issues=[
            ReviewIssue(
                severity="error",
                category="data",
                message="needs rerun",
            )
        ],
        revision_target="data",
    )
    scripted = ScriptedReviewAgent([need_revision, need_revision])
    workflow, data_agent, _ = _build_workflow(
        tmp_path,
        WorkflowPlan(
            task_type="data_only",
            data_analysis_request="Run QC.",
        ),
        review_agent=scripted,
        max_retries=1,
    )
    state = workflow.run(
        "Run QC.", dataset_uri=dataset, task_id="bounded"
    )
    assert state["status"] == "completed_with_issues"
    assert len(data_agent.calls) == 2
    assert state["retry_count"] == 1


def test_review_blocks_condition_comparison_without_metadata(
    tmp_path: Path,
) -> None:
    dataset = _tiny_dataset(tmp_path)
    workflow, data_agent, _ = _build_workflow(
        tmp_path,
        WorkflowPlan(
            task_type="data_only",
            data_analysis_request="Compare disease and control samples.",
        ),
    )
    state = workflow.run(
        "Compare disease and control samples in this dataset.",
        dataset_uri=dataset,
        task_id="design_blocked",
    )
    assert state["status"] == "blocked"
    assert state["review_result"]["status"] == "blocked"
    assert len(data_agent.calls) == 1
    assert Path(state["report_path"]).exists()


def test_planning_failure_marks_workflow_blocked(
    tmp_path: Path,
) -> None:
    workflow = SCMASWorkflow(
        workflow_planner=WorkflowPlanner(
            planner=lambda system, user: "not json",
            max_attempts=1,
        ),
        data_agent=FakeDataAgent(),
        literature_agent=FakeLiteratureAgent(),
        report_generator=ReportGenerator(tmp_path / "reports"),
        artifacts_root=tmp_path / "artifacts",
        reports_root=tmp_path / "reports",
    )
    state = workflow.run("Run QC.", task_id="planning_failure")

    assert state["status"] == "blocked"
    assert state["workflow_plan"] is None
    assert state["errors"]
    assert Path(state["report_path"]).exists()


def test_workflow_planner_retries_invalid_json() -> None:
    calls: list[str] = []

    def fake_planner(system: str, user: str) -> str:
        calls.append(user)
        if len(calls) == 1:
            return "not json"
        return json.dumps(
            {
                "task_type": "data_only",
                "data_analysis_request": "Run QC.",
            }
        )

    planner = WorkflowPlanner(planner=fake_planner, max_attempts=2)
    plan = planner.plan(
        "Run QC.", {"obs_columns": []}, dataset_available=True
    )
    assert plan.task_type == "data_only"
    assert len(calls) == 2
