"""Tests for the Phase 2 Data Analysis Agent (no live LLM calls)."""
from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

from app.agents import (
    AnalysisPlan,
    DataAnalysisAgent,
    PlanGenerationError,
    PlanStep,
    PlanValidationError,
)
from app.agents.validation import validate_plan
from app.tools.single_cell import inspect_adata


def _write_synthetic_dataset(path: Path) -> Path:
    rng = np.random.default_rng(3)
    X = rng.poisson(1.5, size=(60, 40)).astype(np.float32)
    X[:30, :5] += rng.poisson(5.0, size=(30, 5))
    adata = ad.AnnData(X=sp.csr_matrix(X))
    adata.write_h5ad(path)
    return path


def _pipeline_steps() -> list[PlanStep]:
    return [
        PlanStep(tool="compute_qc_metrics", params={}),
        PlanStep(
            tool="filter_cells_and_genes",
            params={"min_genes": 1, "min_cells": 1},
        ),
        PlanStep(tool="normalize_and_log", params={"target_sum": 1e4}),
        PlanStep(
            tool="select_highly_variable_genes",
            params={"n_top_genes": 10},
        ),
        PlanStep(
            tool="run_pca",
            params={"n_comps": 5, "use_highly_variable": True},
        ),
        PlanStep(
            tool="run_neighbors",
            params={"n_neighbors": 5, "n_pcs": 5},
        ),
        PlanStep(tool="run_umap", params={}),
        PlanStep(tool="run_leiden", params={"resolution": 0.5}),
        PlanStep(
            tool="rank_markers",
            params={"groupby": "leiden", "n_genes": 3},
        ),
    ]


def test_validate_plan_rejects_unknown_tool() -> None:
    plan = AnalysisPlan(goal="x", steps=[PlanStep(tool="delete_everything")])
    with pytest.raises(PlanValidationError, match="unknown tool"):
        validate_plan(plan, {"obs_columns": []})


def test_validate_plan_rejects_invalid_params() -> None:
    plan = AnalysisPlan(
        goal="x",
        steps=[
            PlanStep(
                tool="select_highly_variable_genes",
                params={"n_top_genes": 0},
            )
        ],
    )
    with pytest.raises(PlanValidationError, match="invalid parameters"):
        validate_plan(plan, {"obs_columns": []})


def test_validate_plan_rejects_extra_param() -> None:
    plan = AnalysisPlan(
        goal="x",
        steps=[PlanStep(tool="compute_qc_metrics", params={"bogus": 1})],
    )
    with pytest.raises(PlanValidationError, match="invalid parameters"):
        validate_plan(plan, {"obs_columns": []})


def test_validate_plan_requires_prerequisites() -> None:
    plan = AnalysisPlan(
        goal="x",
        steps=[PlanStep(tool="run_pca", params={"n_comps": 5})],
    )
    with pytest.raises(PlanValidationError, match="normalize_and_log"):
        validate_plan(plan, {"obs_columns": []})


def test_validate_plan_checks_marker_groupby() -> None:
    plan = AnalysisPlan(
        goal="x",
        steps=[
            PlanStep(tool="normalize_and_log", params={}),
            PlanStep(
                tool="rank_markers",
                params={"groupby": "cell_type"},
            ),
        ],
    )
    with pytest.raises(PlanValidationError, match="obs column 'cell_type'"):
        validate_plan(plan, {"obs_columns": []})


def test_validate_plan_tracks_created_cluster_column() -> None:
    plan = AnalysisPlan(goal="x", steps=_pipeline_steps()[:6] + [
        PlanStep(tool="run_leiden", params={"key_added": "clusters"}),
        PlanStep(tool="rank_markers", params={"groupby": "clusters"}),
    ])
    validate_plan(plan, {"obs_columns": []})


def test_plan_retries_after_invalid_json() -> None:
    calls: list[str] = []

    def planner(system: str, user: str) -> str:
        calls.append(user)
        if len(calls) == 1:
            return "not json"
        return json.dumps(
            {
                "goal": "inspect",
                "steps": [{"tool": "inspect_dataset", "params": {}}],
            }
        )

    agent = DataAnalysisAgent(planner=planner, max_plan_attempts=2)
    plan = agent.plan(
        "Inspect the data", {"obs_columns": [], "n_obs": 1, "n_vars": 1}
    )
    assert plan.steps[0].tool == "inspect_dataset"
    assert len(calls) == 2
    assert "previous answer was invalid" in calls[1].lower()
    assert "compute_qc_metrics" in calls[0]


def test_plan_retries_after_validation_error() -> None:
    calls: list[str] = []

    def planner(system: str, user: str) -> str:
        calls.append(user)
        if len(calls) == 1:
            return json.dumps(
                {
                    "goal": "x",
                    "steps": [
                        {"tool": "filter_cells_and_genes", "params": {}}
                    ],
                }
            )
        return json.dumps(
            {
                "goal": "x",
                "steps": [{"tool": "compute_qc_metrics", "params": {}}],
            }
        )

    agent = DataAnalysisAgent(planner=planner, max_plan_attempts=2)
    plan = agent.plan("qc", {"obs_columns": []})
    assert plan.steps[0].tool == "compute_qc_metrics"
    assert len(calls) == 2


def test_plan_raises_after_attempts() -> None:
    agent = DataAnalysisAgent(
        planner=lambda system, user: "still invalid",
        max_plan_attempts=2,
    )
    with pytest.raises(PlanGenerationError):
        agent.plan("x", {"obs_columns": []})


def test_execute_plan_success(tmp_path: Path) -> None:
    dataset_path = _write_synthetic_dataset(tmp_path / "tiny.h5ad")
    plan = AnalysisPlan(goal="test pipeline", steps=_pipeline_steps())
    agent = DataAnalysisAgent(planner=lambda system, user: "{}")
    result = agent.execute(plan, dataset_path, tmp_path / "out")

    assert result.status == "success", result.error
    assert len(result.step_results) == len(plan.steps)
    assert (tmp_path / "out" / "processed.h5ad").exists()
    assert (tmp_path / "out" / "provenance.json").exists()
    assert (tmp_path / "out" / "plan.json").exists()
    assert (tmp_path / "out" / "result.json").exists()

    marker_result = result.step_results[-1]
    assert marker_result.tool == "rank_markers"
    assert marker_result.artifacts
    assert Path(marker_result.artifacts[0]).exists()


def test_execute_returns_failed_result_on_tool_error(tmp_path: Path) -> None:
    dataset_path = _write_synthetic_dataset(tmp_path / "tiny.h5ad")
    plan = AnalysisPlan(
        goal="filter with mito threshold",
        steps=[
            PlanStep(tool="compute_qc_metrics", params={}),
            PlanStep(
                tool="filter_cells_and_genes",
                params={"min_genes": 1, "min_cells": 1, "max_pct_mt": 5},
            ),
        ],
    )
    agent = DataAnalysisAgent(planner=lambda system, user: "{}")
    result = agent.execute(plan, dataset_path, tmp_path / "out")

    assert result.status == "failed"
    assert result.error is not None
    assert "pct_counts_mt is unavailable" in result.error
    assert len(result.step_results) == 1


def test_execute_uses_dataset_obs_columns(tmp_path: Path) -> None:
    dataset_path = _write_synthetic_dataset(tmp_path / "tiny.h5ad")
    plan = AnalysisPlan(goal="test", steps=_pipeline_steps())
    agent = DataAnalysisAgent(planner=lambda system, user: "{}")
    summary = inspect_adata(ad.read_h5ad(dataset_path))
    result = agent.execute(
        plan, dataset_path, tmp_path / "out", dataset_summary=summary
    )
    assert result.status == "success", result.error
