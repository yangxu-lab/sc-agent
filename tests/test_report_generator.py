"""Tests for Markdown report generation."""
from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from app.agents import ReportGenerator
from app.tools.single_cell import (
    compute_qc_metrics,
    normalize_and_log,
    rank_markers,
)


def _state(**overrides) -> dict:
    state = {
        "task_id": "t1",
        "status": "completed",
        "user_query": "Run QC and cluster",
        "dataset_uri": "data/raw/pbmc3k.h5ad",
        "workflow_plan": {
            "task_type": "data_only",
            "data_analysis_request": "Run QC and cluster",
            "literature_topic": None,
            "missing_information": [],
            "rationale": "test",
        },
        "data_schema": {
            "n_obs": 10,
            "n_vars": 20,
            "obs_columns": [],
            "var_columns": [{"name": "gene_ids"}],
            "warnings": [],
        },
        "analysis_result": {
            "status": "success",
            "plan": {
                "goal": "test goal",
                "steps": [{"tool": "inspect_dataset", "params": {}}],
            },
            "step_results": [
                {
                    "tool": "inspect_dataset",
                    "params": {},
                    "summary": {"n_obs": 10},
                    "artifacts": [],
                }
            ],
            "artifacts": ["x.h5ad"],
        },
        "literature_result": None,
        "review_result": {
            "status": "passed",
            "issues": [],
            "summary": "ok",
            "revision_target": "none",
        },
        "errors": [],
    }
    state.update(overrides)
    return state


def test_report_generator_writes_markdown(tmp_path: Path) -> None:
    path = ReportGenerator(tmp_path).generate(_state())
    text = path.read_text(encoding="utf-8")
    assert "# SC-MAS Analysis Report" in text
    assert "## Workflow plan" in text
    assert "## Data analysis" in text
    assert "## Literature evidence" in text
    assert "## Review" in text
    assert "Cells are not biological replicates" in text
    assert "No literature result" in text
    assert "x.h5ad" in text


def test_report_includes_verbatim_evidence_extracts(
    tmp_path: Path,
) -> None:
    literature = {
        "pmids": ["123"],
        "retrieved_pmids": ["123"],
        "query": "CD3D T-cell",
        "total_count": 1,
        "evidence": [
            {
                "pmid": "123",
                "chunk_id": "123:abstract:0",
                "text": "CD3D is a T-cell marker.",
                "source_type": "abstract",
                "title": "T-cell paper",
                "year": 2024,
            }
        ],
        "claims": [
            {
                "text": "CD3D is a T-cell marker.",
                "pmid": "123",
                "chunk_id": "123:abstract:0",
                "support_type": "verbatim",
                "source_type": "abstract",
                "title": "T-cell paper",
                "year": 2024,
            }
        ],
    }
    text = ReportGenerator(tmp_path).generate(
        _state(literature_result=literature)
    ).read_text(encoding="utf-8")
    assert "### Verbatim evidence extracts" in text
    assert "CD3D is a T-cell marker." in text
    assert "PMID 123" in text
    assert "Retrieved candidates: 1 PMIDs" in text


def test_report_generator_handles_blocked_state(tmp_path: Path) -> None:
    path = ReportGenerator(tmp_path).generate(
        {
            "task_id": "blocked",
            "status": "blocked",
            "user_query": "Run QC",
            "workflow_plan": {
                "task_type": "blocked",
                "missing_information": ["no dataset"],
            },
            "errors": ["Workflow blocked: no dataset"],
        }
    )
    text = path.read_text(encoding="utf-8")
    assert "blocked" in text
    assert "No data analysis result" in text
    assert "Review was not run" in text
    assert "no dataset" in text


def test_report_includes_references_and_reproducibility(
    tmp_path: Path,
) -> None:
    provenance = tmp_path / "provenance.json"
    provenance.write_text(
        json.dumps(
            [{"step": "qc", "versions": {"scanpy": "1.13.1", "anndata": "0.14.0"}}]
        )
    )
    state = _state(
        literature_result={
            "pmids": ["123"],
            "evidence": [
                {
                    "pmid": "123",
                    "title": "T-cell paper",
                    "year": 2024,
                    "doi": "10.1/x",
                    "source_type": "abstract",
                    "chunk_id": "123:abstract:0",
                    "text": "CD3D is a T-cell marker.",
                }
            ],
            "query": "CD3D",
            "total_count": 1,
        },
        analysis_result={
            **_state()["analysis_result"],
            "artifacts": [str(provenance)],
        },
        data_schema={
            **_state()["data_schema"],
            "file_sha256": "abc123",
        },
    )
    text = ReportGenerator(tmp_path).generate(state).read_text(
        encoding="utf-8"
    )
    assert "## References" in text
    assert "PMID 123" in text
    assert "DOI: 10.1/x" in text
    assert "## Reproducibility" in text
    assert "abc123" in text
    assert "scanpy=1.13.1" in text


def test_report_spreads_evidence_across_pmids(tmp_path: Path) -> None:
    evidence = [
        {
            "pmid": "1",
            "title": "Paper 1",
            "year": 2024,
            "doi": None,
            "source_type": "abstract",
            "chunk_id": f"1:abstract:{index}",
            "text": f"chunk-one-{index}",
        }
        for index in range(6)
    ]
    evidence.append(
        {
            "pmid": "2",
            "title": "Paper 2",
            "year": 2025,
            "doi": "10.2/x",
            "source_type": "abstract",
            "chunk_id": "2:abstract:0",
            "text": "chunk-two",
        }
    )
    state = _state(
        dataset_uri=None,
        literature_result={
            "pmids": ["1", "2"],
            "evidence": evidence,
            "query": "q",
            "total_count": 2,
        },
    )
    text = ReportGenerator(tmp_path).generate(state).read_text(
        encoding="utf-8"
    )
    assert "chunk-one-0" in text
    assert "chunk-two" in text


def test_report_embeds_generated_figures(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    X = rng.poisson(2.0, size=(30, 20)).astype(np.float32)
    var_names = ["MT-CO1"] + [f"G{i}" for i in range(1, 20)]
    adata = ad.AnnData(
        X=sp.csr_matrix(X),
        var=pd.DataFrame(index=var_names),
    )
    compute_qc_metrics(adata)
    normalize_and_log(adata, target_sum=1e4)
    adata.obs["leiden"] = pd.Categorical(["0"] * 15 + ["1"] * 15)
    adata.obsm["X_umap"] = rng.normal(size=(30, 2))
    rank_markers(adata, groupby="leiden", n_genes=5)
    processed = tmp_path / "processed.h5ad"
    adata.write_h5ad(processed)

    state = _state(
        dataset_uri=None,
        literature_result=None,
        analysis_result={
            **_state()["analysis_result"],
            "artifacts": [str(processed)],
        },
    )
    text = ReportGenerator(tmp_path).generate(state).read_text(
        encoding="utf-8"
    )
    assert "## Figures" in text
    assert "qc_violin.png" in text
    assert (tmp_path / "figures" / "t1" / "qc_violin.png").exists()
