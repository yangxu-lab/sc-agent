"""Tests for the deterministic Review Agent."""
from __future__ import annotations

from app.agents import ReviewAgent


def _data_result(status: str = "success", steps: bool = True) -> dict:
    return {
        "status": status,
        "step_results": [{"tool": "inspect_dataset"}] if steps else [],
        "artifacts": ["provenance.json"],
        "error": None if status == "success" else "boom",
    }


def _lit_result(pmids=("123",), with_evidence: bool = True) -> dict:
    evidence = (
        [
            {
                "pmid": "123",
                "chunk_id": "123:abstract:0",
                "text": "CD3D is a T-cell marker.",
                "source_type": "abstract",
            }
        ]
        if with_evidence
        else []
    )
    return {
        "pmids": list(pmids),
        "evidence": evidence,
        "query": "CD3D T-cell",
    }


def _state(**overrides) -> dict:
    state = {
        "user_query": "Run QC and cluster the cells",
        "requires_data": True,
        "requires_literature": True,
        "analysis_result": _data_result(),
        "literature_result": _lit_result(),
        "data_schema": {"obs_columns": []},
    }
    state.update(overrides)
    return state


def test_review_passes_complete_results() -> None:
    result = ReviewAgent().review(_state())
    assert result.status == "passed"
    assert result.revision_target == "none"


def test_review_requires_data_revision() -> None:
    result = ReviewAgent().review(
        _state(
            analysis_result=None,
            requires_literature=False,
            literature_result=None,
        )
    )
    assert result.status == "needs_revision"
    assert result.revision_target == "data"
    assert any(issue.category == "data" for issue in result.issues)


def test_review_requires_both_revisions() -> None:
    result = ReviewAgent().review(
        _state(analysis_result=None, literature_result=None)
    )
    assert result.status == "needs_revision"
    assert result.revision_target == "both"


def test_review_detects_orphan_pmid() -> None:
    result = ReviewAgent().review(
        _state(literature_result=_lit_result(pmids=("999",)))
    )
    assert result.status == "needs_revision"
    assert result.revision_target == "literature"
    assert any("not present" in issue.message for issue in result.issues)


def test_review_blocks_condition_comparison_without_replication() -> None:
    result = ReviewAgent().review(
        _state(
            user_query="Compare disease and control samples",
            data_schema={"obs_columns": []},
        )
    )
    assert result.status == "blocked"
    assert result.revision_target == "none"
    assert any(
        issue.category == "statistical_design" for issue in result.issues
    )


def test_review_allows_condition_comparison_with_donor_metadata() -> None:
    result = ReviewAgent().review(
        _state(
            user_query="Compare disease and control samples",
            data_schema={
                "obs_columns": [
                    {"name": "donor_id"},
                    {"name": "condition"},
                ]
            },
        )
    )
    assert result.status == "passed"


def test_review_quality_control_is_not_condition_comparison() -> None:
    result = ReviewAgent().review(
        _state(
            user_query="Run quality control and cluster",
            data_schema={"obs_columns": []},
        )
    )
    assert result.status == "passed"


def test_review_missing_literature_evidence_is_warning() -> None:
    result = ReviewAgent().review(
        _state(literature_result=_lit_result(pmids=(), with_evidence=False))
    )
    assert result.status == "passed"
    assert any(issue.severity == "warning" for issue in result.issues)


def test_review_warns_missing_evidence_for_pmid() -> None:
    result = ReviewAgent().review(
        _state(literature_result=_lit_result(pmids=("123", "999")))
    )
    assert result.status == "passed"
    assert any(
        "no evidence chunk" in issue.message for issue in result.issues
    )


def test_review_warns_when_extract_lacks_query_gene() -> None:
    literature = {
        "pmids": ["123"],
        "evidence": [
            {
                "pmid": "123",
                "chunk_id": "123:abstract:0",
                "text": "Delta opioid receptor mRNA was detected in T cells.",
            }
        ],
        "claims": [
            {
                "text": "Delta opioid receptor mRNA was detected in T cells.",
                "pmid": "123",
                "chunk_id": "123:abstract:0",
                "support_type": "verbatim",
            }
        ],
    }
    result = ReviewAgent().review(
        _state(
            user_query="Find evidence that CD3D is a T-cell marker.",
            literature_result=literature,
        )
    )
    assert result.status == "passed"
    assert any(
        issue.category == "relevance" and issue.severity == "warning"
        for issue in result.issues
    )


def test_review_accepts_verbatim_claim() -> None:
    literature = _lit_result()
    literature["claims"] = [
        {
            "text": "CD3D is a T-cell marker.",
            "pmid": "123",
            "chunk_id": "123:abstract:0",
            "support_type": "verbatim",
        }
    ]
    result = ReviewAgent().review(
        _state(literature_result=literature)
    )
    assert result.status == "passed"


def test_review_rejects_unsupported_claim() -> None:
    literature = _lit_result()
    literature["claims"] = [
        {
            "text": "CD3D marks cardiomyocytes.",
            "pmid": "123",
            "chunk_id": "123:abstract:0",
            "support_type": "verbatim",
        }
    ]
    result = ReviewAgent().review(
        _state(literature_result=literature)
    )
    assert result.status == "needs_revision"
    assert result.revision_target == "literature"
    assert any(
        issue.category == "citation" and issue.severity == "error"
        for issue in result.issues
    )


def test_review_warns_when_mito_filter_threshold_missing() -> None:
    analysis = {
        "status": "success",
        "artifacts": ["provenance.json"],
        "step_results": [
            {
                "tool": "compute_qc_metrics",
                "params": {},
                "summary": {"has_mito": True},
            },
            {
                "tool": "filter_cells_and_genes",
                "params": {"max_pct_mt": None},
                "summary": {"n_obs_after": 10},
            },
        ],
    }
    result = ReviewAgent().review(
        _state(
            analysis_result=analysis,
            requires_literature=False,
            literature_result=None,
        )
    )
    assert result.status == "passed"
    assert any(
        issue.category == "qc" and issue.severity == "warning"
        for issue in result.issues
    )


def test_review_no_qc_warning_when_mito_threshold_set() -> None:
    analysis = {
        "status": "success",
        "artifacts": ["provenance.json"],
        "step_results": [
            {
                "tool": "compute_qc_metrics",
                "params": {},
                "summary": {"has_mito": True},
            },
            {
                "tool": "filter_cells_and_genes",
                "params": {"max_pct_mt": 5.0},
                "summary": {"n_obs_after": 10},
            },
        ],
    }
    result = ReviewAgent().review(
        _state(
            analysis_result=analysis,
            requires_literature=False,
            literature_result=None,
        )
    )
    assert not any(issue.category == "qc" for issue in result.issues)
