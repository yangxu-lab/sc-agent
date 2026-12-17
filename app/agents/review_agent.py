"""Deterministic Review Agent for SC-MAS.

Checks data-analysis/literature results for missing components, citation
integrity, and the most important statistical-design constraint: cells are not
independent biological replicates.
"""
from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..tools.literature import claim_is_supported


class ReviewIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    severity: Literal["info", "warning", "error"]
    category: str
    message: str
    evidence: list[str] = Field(default_factory=list)
    suggested_action: str | None = None


class ReviewResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["passed", "needs_revision", "blocked"]
    issues: list[ReviewIssue] = Field(default_factory=list)
    summary: str | None = None
    revision_target: Literal["data", "literature", "both", "none"] = "none"


def _obs_column_names(data_schema: dict[str, Any]) -> list[str]:
    names: list[str] = []
    for column in data_schema.get("obs_columns", []) or []:
        if isinstance(column, dict) and column.get("name"):
            names.append(str(column["name"]))
        elif isinstance(column, str):
            names.append(column)
    return names


def _mentions_condition_comparison(query: str) -> bool:
    cleaned = re.sub(r"quality\s+control", " ", query or "", flags=re.I)
    return bool(
        re.search(
            r"\b(disease|control|condition|differential|treatment|healthy|donor)\b",
            cleaned,
            flags=re.I,
        )
    )


_GENE_TOKEN_RE = re.compile(r"\b[A-Z][A-Z0-9-]*\d[A-Z0-9-]*\b")


def _gene_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    for token in _GENE_TOKEN_RE.findall(text or ""):
        if token not in tokens:
            tokens.append(token)
    return tokens


def _has_replication_metadata(columns: list[str]) -> bool:
    keywords = (
        "donor",
        "sample",
        "patient",
        "subject",
        "condition",
        "group",
        "disease",
        "treatment",
        "individual",
        "replicate",
    )
    return any(
        any(keyword in column.lower() for keyword in keywords)
        for column in columns
    )


class ReviewAgent:
    """Review structured workflow state without calling an LLM."""

    def review(self, state: dict[str, Any]) -> ReviewResult:
        issues: list[ReviewIssue] = []
        targets: set[str] = set()
        blocked = False

        requires_data = bool(state.get("requires_data"))
        requires_literature = bool(state.get("requires_literature"))
        analysis_result = state.get("analysis_result") or {}
        literature_result = state.get("literature_result") or {}
        data_schema = state.get("data_schema") or {}
        user_query = str(state.get("user_query") or "")

        if requires_data:
            if not analysis_result:
                issues.append(
                    ReviewIssue(
                        severity="error",
                        category="data",
                        message="No data analysis result was produced.",
                        suggested_action="Run data analysis for the requested task.",
                    )
                )
                targets.add("data")
            else:
                if analysis_result.get("status") != "success":
                    error = analysis_result.get("error")
                    message = "Data analysis did not complete successfully."
                    if error:
                        message += f" {error}"
                    issues.append(
                        ReviewIssue(
                            severity="error",
                            category="data",
                            message=message,
                            suggested_action="Inspect the data analysis error and retry.",
                        )
                    )
                    targets.add("data")
                if not analysis_result.get("step_results"):
                    issues.append(
                        ReviewIssue(
                            severity="error",
                            category="data",
                            message="Analysis result contains no executed steps.",
                            suggested_action="Re-run the analysis plan.",
                        )
                    )
                    targets.add("data")

            if analysis_result:
                step_results = analysis_result.get("step_results") or []
                by_tool = {
                    str(item.get("tool")): item
                    for item in step_results
                    if isinstance(item, dict) and item.get("tool")
                }
                qc_step = by_tool.get("compute_qc_metrics")
                filter_step = by_tool.get("filter_cells_and_genes")
                if qc_step is not None:
                    qc_summary = qc_step.get("summary") or {}
                    if qc_summary.get("has_mito"):
                        if filter_step is None:
                            issues.append(
                                ReviewIssue(
                                    severity="warning",
                                    category="qc",
                                    message=(
                                        "Mitochondrial genes were detected, but "
                                        "no filter_cells_and_genes step was run."
                                    ),
                                    suggested_action=(
                                        "Consider filtering cells by "
                                        "mitochondrial content or justify why not."
                                    ),
                                )
                            )
                        else:
                            filter_params = (
                                filter_step.get("params")
                                or (filter_step.get("summary") or {}).get("params")
                                or {}
                            )
                            if filter_params.get("max_pct_mt") is None:
                                issues.append(
                                    ReviewIssue(
                                        severity="warning",
                                        category="qc",
                                        message=(
                                            "Mitochondrial genes were detected, "
                                            "but max_pct_mt was not set in "
                                            "filter_cells_and_genes."
                                        ),
                                        suggested_action=(
                                            "Consider setting max_pct_mt "
                                            "(for example 5-10%) or justify why "
                                            "it was not used."
                                        ),
                                    )
                                )
                artifacts = [
                    str(artifact)
                    for artifact in analysis_result.get("artifacts") or []
                ]
                if not any(
                    artifact.endswith("provenance.json")
                    for artifact in artifacts
                ):
                    issues.append(
                        ReviewIssue(
                            severity="warning",
                            category="provenance",
                            message=(
                                "Analysis result does not list a "
                                "provenance.json artifact."
                            ),
                            suggested_action=(
                                "Ensure provenance is recorded for reproducibility."
                            ),
                        )
                    )

            columns = _obs_column_names(data_schema)
            if _mentions_condition_comparison(
                user_query
            ) and not _has_replication_metadata(columns):
                issues.append(
                    ReviewIssue(
                        severity="error",
                        category="statistical_design",
                        message=(
                            "The request appears to require a condition-level "
                            "comparison, but the dataset exposes no "
                            "donor/sample/condition metadata. Cells cannot be "
                            "treated as independent biological replicates."
                        ),
                        evidence=[f"obs_columns={columns}"],
                        suggested_action=(
                            "Use a dataset with donor/sample-level replication "
                            "and consider sample-level pseudobulk analysis; "
                            "otherwise label the analysis exploratory."
                        ),
                    )
                )
                blocked = True

        if requires_literature:
            if not literature_result:
                issues.append(
                    ReviewIssue(
                        severity="error",
                        category="literature",
                        message="No literature retrieval result was produced.",
                        suggested_action="Run the literature search.",
                    )
                )
                targets.add("literature")
            else:
                pmids = [
                    str(pmid) for pmid in literature_result.get("pmids", [])
                ]
                evidence = literature_result.get("evidence", []) or []
                pmid_set = set(pmids)

                if not evidence:
                    issues.append(
                        ReviewIssue(
                            severity="warning",
                            category="evidence",
                            message="No literature evidence chunks were retrieved.",
                            suggested_action=(
                                "Broaden the search query or verify PubMed "
                                "connectivity."
                            ),
                        )
                    )
                if not pmids:
                    issues.append(
                        ReviewIssue(
                            severity="warning",
                            category="evidence",
                            message="No PMIDs were retrieved.",
                            suggested_action="Check the PubMed query.",
                        )
                    )

                orphan_pmids = sorted(
                    {
                        str(evidence_item.get("pmid"))
                        for evidence_item in evidence
                        if evidence_item.get("pmid")
                        and str(evidence_item.get("pmid")) not in pmid_set
                    }
                )
                if orphan_pmids:
                    issues.append(
                        ReviewIssue(
                            severity="error",
                            category="evidence",
                            message=(
                                "Evidence contains PMID(s) not present in the "
                                "retrieved PMID list: "
                                + ", ".join(orphan_pmids)
                            ),
                            evidence=orphan_pmids,
                            suggested_action=(
                                "Re-run literature retrieval and verify "
                                "citation provenance."
                            ),
                        )
                    )
                    targets.add("literature")

                bad_chunks = [
                    str(item.get("chunk_id") or "<missing>")
                    for item in evidence
                    if not item.get("chunk_id") or not item.get("text")
                ]
                if bad_chunks:
                    issues.append(
                        ReviewIssue(
                            severity="error",
                            category="evidence",
                            message="Some evidence chunks lack chunk_id or text.",
                            evidence=bad_chunks[:10],
                            suggested_action="Rebuild the evidence chunks.",
                        )
                    )
                    targets.add("literature")

                evidence_pmids = {
                    str(item.get("pmid"))
                    for item in evidence
                    if item.get("pmid")
                }
                missing_evidence_pmids = sorted(
                    pmid for pmid in pmid_set if pmid not in evidence_pmids
                )
                if missing_evidence_pmids:
                    issues.append(
                        ReviewIssue(
                            severity="warning",
                            category="evidence",
                            message=(
                                "Some retrieved PMIDs have no evidence chunk: "
                                + ", ".join(missing_evidence_pmids)
                            ),
                            evidence=missing_evidence_pmids,
                            suggested_action=(
                                "Fetch abstracts for these PMIDs or report "
                                "that no abstract was available."
                            ),
                        )
                    )

                claims = literature_result.get("claims") or []
                if "claims" in literature_result:
                    evidence_by_chunk = {
                        str(item.get("chunk_id")): item
                        for item in evidence
                        if isinstance(item, dict)
                        and item.get("chunk_id")
                    }
                    if evidence and not claims:
                        issues.append(
                            ReviewIssue(
                                severity="warning",
                                category="citation",
                                message=(
                                    "No verbatim evidence extracts were "
                                    "extracted."
                                ),
                                suggested_action=(
                                    "Extract verbatim evidence statements with "
                                    "PMID/chunk citations."
                                ),
                            )
                        )
                    bad_claims: list[str] = []
                    for index, claim in enumerate(claims):
                        if not isinstance(claim, dict):
                            bad_claims.append(
                                f"claim[{index}] is not an object"
                            )
                            continue
                        pmid = str(claim.get("pmid") or "")
                        chunk_id = str(claim.get("chunk_id") or "")
                        if pmid not in pmid_set:
                            bad_claims.append(
                                f"claim[{index}] cites unknown PMID {pmid}"
                            )
                            continue
                        if chunk_id not in evidence_by_chunk:
                            bad_claims.append(
                                f"claim[{index}] cites unknown chunk {chunk_id}"
                            )
                            continue
                        if not claim_is_supported(claim, evidence):
                            bad_claims.append(
                                f"claim[{index}] is not verbatim in {chunk_id}"
                            )
                    if bad_claims:
                        issues.append(
                            ReviewIssue(
                                severity="error",
                                category="citation",
                                message=(
                                    "Some verbatim evidence extracts are not "
                                    "verifiably supported by their cited "
                                    "evidence chunks: "
                                    + "; ".join(bad_claims[:10])
                                ),
                                evidence=bad_claims[:10],
                                suggested_action=(
                                    "Re-extract verbatim statements tied to "
                                    "the cited PMID/chunk, or remove "
                                    "unsupported claims."
                                ),
                            )
                        )
                        targets.add("literature")

                topic = str(
                    (state.get("workflow_plan") or {}).get(
                        "literature_topic"
                    )
                    or user_query
                )
                gene_tokens = _gene_tokens(topic)
                if gene_tokens and claims:
                    missing_gene_claims = []
                    for index, claim in enumerate(claims):
                        if not isinstance(claim, dict):
                            continue
                        text = str(claim.get("text") or "")
                        if not any(
                            token in text for token in gene_tokens
                        ):
                            missing_gene_claims.append(f"claim[{index}]")
                    if missing_gene_claims:
                        issues.append(
                            ReviewIssue(
                                severity="warning",
                                category="relevance",
                                message=(
                                    "Some verbatim evidence extracts do not "
                                    "explicitly mention the query gene(s) "
                                    + ", ".join(gene_tokens)
                                    + ": "
                                    + ", ".join(missing_gene_claims[:10])
                                ),
                                evidence=missing_gene_claims[:10],
                                suggested_action=(
                                    "Check whether these extracts are relevant "
                                    "context or off-topic; prioritize evidence "
                                    "that directly addresses the query genes."
                                ),
                            )
                        )

        if blocked:
            status: Literal["passed", "needs_revision", "blocked"] = "blocked"
            revision_target: Literal[
                "data", "literature", "both", "none"
            ] = "none"
        elif targets:
            status = "needs_revision"
            if targets == {"data", "literature"}:
                revision_target = "both"
            elif "data" in targets:
                revision_target = "data"
            else:
                revision_target = "literature"
        else:
            status = "passed"
            revision_target = "none"

        if status == "passed":
            if issues:
                summary = (
                    "Review passed with warnings: no blocking issues were "
                    "found, but some issues should be reviewed."
                )
            else:
                summary = (
                    "Review passed: requested components completed and no "
                    "blocking issues were found."
                )
        elif status == "blocked":
            summary = (
                "Review blocked: at least one critical issue prevents valid "
                "inference."
            )
        else:
            summary = (
                "Review requires revision: one or more requested components "
                "need to be re-run."
            )

        return ReviewResult(
            status=status,
            issues=issues,
            summary=summary,
            revision_target=revision_target,
        )
