"""Tests for the single-agent ablation baseline (offline)."""
from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import scipy.sparse as sp

from app.agents.literature_agent import LiteratureResult
from app.agents.schemas import AnalysisResult, ToolStepResult
from app.tools.literature import Evidence
from app.workflows import SingleAgentWorkflow


def _tiny_h5ad(tmp_path: Path) -> Path:
    adata = ad.AnnData(
        X=sp.csr_matrix(np.ones((4, 3), dtype=np.float32))
    )
    path = tmp_path / "tiny.h5ad"
    adata.write_h5ad(path)
    return path


class FakeDataAgent:
    def __init__(self):
        self.calls: list[tuple] = []

    def execute(
        self, plan, dataset_path, output_dir, *, dataset_summary=None
    ):
        self.calls.append(
            (plan, str(dataset_path), str(output_dir), dataset_summary)
        )
        step = ToolStepResult(
            tool="inspect_dataset",
            params={"head": 5},
            summary={"n_obs": 4, "n_vars": 3},
            artifacts=[],
        )
        return AnalysisResult(
            status="success",
            dataset_path=str(dataset_path),
            plan=plan,
            step_results=[step],
            artifacts=["provenance.json"],
        )


class FakeLiteratureAgent:
    def __init__(self):
        self.calls: list[tuple] = []

    def search(
        self,
        topic,
        *,
        retmax=5,
        top_k=5,
        query_plan=None,
    ):
        self.calls.append((topic, retmax, top_k, query_plan))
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
            query=query_plan.query if query_plan else "CD3D AND T-cell",
            pmids=["123"],
            evidence=[evidence],
            total_count=1,
            rationale=query_plan.rationale if query_plan else None,
        )


def _both_payload() -> dict:
    return {
        "task_type": "data_and_literature",
        "data_analysis_request": "Run QC.",
        "data_plan": {
            "goal": "fake analysis",
            "steps": [
                {
                    "tool": "inspect_dataset",
                    "params": {"head": 5},
                    "reason": "check dataset",
                }
            ],
            "notes": None,
        },
        "literature_topic": "CD3D T-cell marker",
        "literature_query": {
            "query": "CD3D AND T-cell",
            "rationale": "test",
            "keywords": ["CD3D"],
        },
        "missing_information": [],
        "rationale": "both data and literature requested",
    }


def _build(tmp_path: Path, payload: dict):
    data_agent = FakeDataAgent()
    literature_agent = FakeLiteratureAgent()

    def planner(system: str, user: str) -> str:
        return json.dumps(payload)

    workflow = SingleAgentWorkflow(
        planner=planner,
        data_agent=data_agent,
        literature_agent=literature_agent,
        artifacts_root=tmp_path / "artifacts",
        reports_root=tmp_path / "reports",
    )
    return workflow, data_agent, literature_agent


def test_single_agent_data_and_literature(tmp_path: Path) -> None:
    dataset = _tiny_h5ad(tmp_path)
    workflow, data_agent, literature_agent = _build(
        tmp_path, _both_payload()
    )
    state = workflow.run(
        "Run QC and check literature.",
        dataset_uri=dataset,
        task_id="single_both",
    )

    assert state["status"] == "completed"
    assert state["review_result"]["status"] == "not_run"
    assert state["analysis_result"]["status"] == "success"
    assert state["literature_result"]["pmids"] == ["123"]
    assert len(data_agent.calls) == 1
    assert len(literature_agent.calls) == 1
    assert literature_agent.calls[0][3].query == "CD3D AND T-cell"
    assert Path(state["report_path"]).exists()
    assert "not_run" in Path(state["report_path"]).read_text(
        encoding="utf-8"
    )
    assert (Path(state["task_dir"]) / "single_agent_plan.json").exists()
    assert (Path(state["task_dir"]) / "workflow_state.json").exists()
    assert "adata" not in state


def test_single_agent_blocks_data_without_dataset(
    tmp_path: Path,
) -> None:
    payload = {
        "task_type": "data_only",
        "data_analysis_request": "Run QC.",
        "data_plan": {
            "goal": "fake analysis",
            "steps": [
                {
                    "tool": "inspect_dataset",
                    "params": {"head": 5},
                    "reason": "check dataset",
                }
            ],
            "notes": None,
        },
        "missing_information": [],
    }
    workflow, data_agent, literature_agent = _build(
        tmp_path, payload
    )
    state = workflow.run("Run QC.", task_id="single_blocked")

    assert state["status"] == "blocked"
    assert state["workflow_plan"]["task_type"] == "blocked"
    assert len(data_agent.calls) == 0
    assert len(literature_agent.calls) == 0
    assert any(
        "dataset_uri" in error for error in state["errors"]
    )
    assert Path(state["report_path"]).exists()


def test_single_agent_literature_only(tmp_path: Path) -> None:
    payload = {
        "task_type": "literature_only",
        "literature_topic": "CD3D T-cell marker",
        "literature_query": {
            "query": "CD3D AND T-cell",
            "rationale": "test",
            "keywords": ["CD3D"],
        },
        "missing_information": [],
    }
    workflow, data_agent, literature_agent = _build(
        tmp_path, payload
    )
    state = workflow.run(
        "What does the literature say?", task_id="single_lit"
    )

    assert state["status"] == "completed"
    assert state["analysis_result"] is None
    assert state["literature_result"] is not None
    assert len(data_agent.calls) == 0
    assert len(literature_agent.calls) == 1


def test_single_agent_planner_retries_invalid_json(
    tmp_path: Path,
) -> None:
    calls: list[str] = []

    def planner(system: str, user: str) -> str:
        calls.append(user)
        if len(calls) == 1:
            return "not json"
        return json.dumps(_both_payload())

    workflow = SingleAgentWorkflow(
        planner=planner,
        data_agent=FakeDataAgent(),
        literature_agent=FakeLiteratureAgent(),
        artifacts_root=tmp_path / "artifacts",
        reports_root=tmp_path / "reports",
    )
    plan = workflow.plan(
        "Run QC and check literature.",
        {"obs_columns": []},
        dataset_available=True,
    )
    assert plan.task_type == "data_and_literature"
    assert len(calls) == 2
