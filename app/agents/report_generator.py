"""Markdown report generation for SC-MAS workflow results."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _truncate(text: str, limit: int = 800) -> str:
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)].rstrip() + "..."


def _json_preview(value: Any, limit: int = 800) -> str:
    return _truncate(
        json.dumps(value, ensure_ascii=False, default=str), limit
    )


def _sha256(path: str | Path) -> str | None:
    try:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _find_artifact(state: dict[str, Any], suffix: str) -> str | None:
    analysis = state.get("analysis_result") or {}
    for artifact in analysis.get("artifacts") or []:
        if str(artifact).endswith(suffix):
            return str(artifact)
    for step in analysis.get("step_results") or []:
        for artifact in step.get("artifacts") or []:
            if str(artifact).endswith(suffix):
                return str(artifact)
    return None


def _load_provenance_versions(
    state: dict[str, Any],
) -> dict[str, str] | None:
    path = _find_artifact(state, "provenance.json")
    if not path:
        return None
    try:
        entries = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(entries, list) or not entries:
        return None
    last = entries[-1]
    versions = last.get("versions") if isinstance(last, dict) else None
    if not isinstance(versions, dict):
        return None
    return {str(key): str(value) for key, value in versions.items()}


def _select_evidence_chunks(
    evidence: list[dict[str, Any]], limit: int = 5
) -> list[dict[str, Any]]:
    by_pmid: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    for item in evidence:
        pmid = str(item.get("pmid") or "")
        if not pmid:
            continue
        if pmid not in by_pmid:
            by_pmid[pmid] = []
            order.append(pmid)
        by_pmid[pmid].append(item)

    selected: list[dict[str, Any]] = []
    for pmid in order:
        if len(selected) >= limit:
            break
        selected.append(by_pmid[pmid][0])

    index = 1
    while len(selected) < limit:
        added = False
        for pmid in order:
            if index < len(by_pmid[pmid]):
                selected.append(by_pmid[pmid][index])
                added = True
                if len(selected) >= limit:
                    break
        if not added:
            break
        index += 1
    return selected


def _reference_items(literature: dict[str, Any]) -> list[dict[str, Any]]:
    seen: dict[str, dict[str, Any]] = {}
    for item in literature.get("evidence") or []:
        pmid = str(item.get("pmid") or "")
        if not pmid:
            continue
        if pmid not in seen:
            seen[pmid] = {
                "pmid": pmid,
                "title": item.get("title") or "",
                "year": item.get("year"),
                "doi": item.get("doi"),
                "source_type": item.get("source_type"),
            }
    return list(seen.values())


class ReportGenerator:
    """Write a deterministic Markdown report from the workflow state."""

    def __init__(self, reports_root: str | Path | None = None) -> None:
        self.reports_root = Path(reports_root or PROJECT_ROOT / "reports")
        self.reports_root.mkdir(parents=True, exist_ok=True)

    def generate(self, state: dict[str, Any]) -> Path:
        task_id = str(state.get("task_id") or "unknown")
        report_path = self.reports_root / f"{task_id}.md"
        report_path.parent.mkdir(parents=True, exist_ok=True)

        figures: list[Path] = []
        figure_note: str | None = None
        processed = _find_artifact(state, "processed.h5ad")
        if processed and Path(processed).exists():
            try:
                from ..tools.single_cell.figures import (
                    generate_standard_figures,
                )

                figures = generate_standard_figures(
                    processed,
                    self.reports_root / "figures" / task_id,
                )
            except Exception as exc:  # noqa: BLE001 - report still useful
                figure_note = f"Figure generation failed: {exc}"

        figure_links: list[str] = []
        for figure in figures:
            try:
                figure_links.append(
                    figure.relative_to(self.reports_root).as_posix()
                )
            except ValueError:
                figure_links.append(str(figure))

        report_path.write_text(
            self._render(
                state,
                figures=figure_links,
                figure_note=figure_note,
            ),
            encoding="utf-8",
        )
        return report_path

    def _render(
        self,
        state: dict[str, Any],
        *,
        figures: list[str] | None = None,
        figure_note: str | None = None,
    ) -> str:
        figures = figures or []
        lines: list[str] = []
        lines.append("# SC-MAS Analysis Report")
        lines.append("")
        lines.append(f"- **Task ID:** `{state.get('task_id', '')}`")
        lines.append(f"- **Status:** `{state.get('status', 'unknown')}`")
        lines.append(f"- **User query:** {state.get('user_query', '')}")
        lines.append(
            f"- **Dataset:** `{state.get('dataset_uri') or '(none)'}`"
        )
        lines.append(
            "- **Generated (UTC):** "
            + datetime.now(timezone.utc).isoformat(timespec="seconds")
        )
        lines.append("")

        plan = state.get("workflow_plan") or {}
        lines.append("## Workflow plan")
        lines.append("")
        if plan:
            lines.append(f"- Task type: `{plan.get('task_type')}`")
            lines.append(
                f"- Data analysis request: {plan.get('data_analysis_request')}"
            )
            lines.append(
                f"- Literature topic: {plan.get('literature_topic')}"
            )
            missing = plan.get("missing_information") or []
            lines.append(
                "- Missing information: "
                + (", ".join(str(x) for x in missing) if missing else "(none)")
            )
            if plan.get("rationale"):
                lines.append(f"- Rationale: {plan.get('rationale')}")
        else:
            lines.append("Not available (the task was blocked before planning).")
        lines.append("")

        data_schema = state.get("data_schema") or {}
        dataset_uri = state.get("dataset_uri")
        dataset_sha = data_schema.get("file_sha256")
        if not dataset_sha and dataset_uri:
            dataset_sha = _sha256(dataset_uri)

        lines.append("## Dataset")
        lines.append("")
        if data_schema:
            lines.append(f"- Cells: {data_schema.get('n_obs')}")
            lines.append(f"- Genes: {data_schema.get('n_vars')}")
            obs_columns = data_schema.get("obs_columns") or []
            var_columns = data_schema.get("var_columns") or []
            lines.append(
                "- obs columns: "
                + (
                    ", ".join(
                        str(item.get("name"))
                        for item in obs_columns
                        if isinstance(item, dict)
                    )
                    or "(none)"
                )
            )
            lines.append(
                "- var columns: "
                + (
                    ", ".join(
                        str(item.get("name"))
                        for item in var_columns
                        if isinstance(item, dict)
                    )
                    or "(none)"
                )
            )
            warnings = data_schema.get("warnings") or []
            if warnings:
                lines.append("- Warnings: " + "; ".join(str(w) for w in warnings))
        else:
            lines.append("No dataset schema available.")
        if dataset_sha:
            lines.append(f"- Dataset SHA256: `{dataset_sha}`")
        lines.append("")

        analysis = state.get("analysis_result") or {}
        lines.append("## Data analysis")
        lines.append("")
        if analysis:
            lines.append(f"- Status: `{analysis.get('status')}`")
            if analysis.get("error"):
                lines.append(f"- Error: {analysis.get('error')}")
            data_plan = analysis.get("plan") or {}
            if data_plan.get("goal"):
                lines.append(f"- Goal: {data_plan.get('goal')}")

            steps = data_plan.get("steps") or []
            if steps:
                lines.append("")
                lines.append("### Planned steps")
                lines.append("")
                for index, step in enumerate(steps, 1):
                    lines.append(
                        f"{index}. **{step.get('tool')}** — params: "
                        f"`{_json_preview(step.get('params', {}), 300)}`"
                    )
                    if step.get("reason"):
                        lines.append(f"   - Reason: {step.get('reason')}")

            step_results = analysis.get("step_results") or []
            if step_results:
                lines.append("")
                lines.append("### Executed steps")
                lines.append("")
                for index, result in enumerate(step_results, 1):
                    lines.append(
                        f"{index}. **{result.get('tool')}** — summary: "
                        f"`{_json_preview(result.get('summary', {}), 700)}`"
                    )
                    for artifact in result.get("artifacts", []) or []:
                        lines.append(f"   - Artifact: `{artifact}`")

            artifacts = analysis.get("artifacts") or []
            if artifacts:
                lines.append("")
                lines.append("### Analysis artifacts")
                lines.append("")
                for artifact in artifacts:
                    lines.append(f"- `{artifact}`")
        else:
            lines.append("No data analysis result.")
        lines.append("")

        lines.append("## Figures")
        lines.append("")
        if figures:
            for figure in figures:
                name = Path(figure).stem.replace("_", " ")
                lines.append(f"![{name}]({figure})")
                lines.append("")
        else:
            lines.append("No figures were generated.")
        if figure_note:
            lines.append(f"- {figure_note}")
        lines.append("")

        literature = state.get("literature_result") or {}
        lines.append("## Literature evidence")
        lines.append("")
        if literature:
            lines.append(f"- Query: `{literature.get('query', '')}`")
            lines.append(f"- Total PubMed hits: {literature.get('total_count')}")
            lines.append(
                "- PMIDs: "
                + (", ".join(str(p) for p in literature.get("pmids", [])) or "(none)")
            )
            retrieved_pmids = literature.get("retrieved_pmids") or []
            if retrieved_pmids:
                lines.append(
                    f"- Retrieved candidates: {len(retrieved_pmids)} PMIDs "
                    f"(selected for evidence: "
                    f"{len(literature.get('pmids') or [])})"
                )
            claims = literature.get("claims") or []
            if claims:
                lines.append("")
                lines.append("### Verbatim evidence extracts")
                lines.append("")
                for index, claim in enumerate(claims, 1):
                    lines.append(
                        f"{index}. {claim.get('text')} — **PMID "
                        f"{claim.get('pmid')}** "
                        f"(`{claim.get('chunk_id')}`, "
                        f"{claim.get('support_type', 'verbatim')})"
                    )
                lines.append("")
                lines.append(
                    "_These are verbatim extracts from the cited evidence "
                    "chunks, not a synthesized conclusion; relevance to the "
                    "question must be judged separately._"
                )
            evidence = literature.get("evidence") or []
            if evidence and not claims:
                lines.append("")
                lines.append("No key evidence statements were extracted.")
            if evidence:
                lines.append("")
                lines.append("### Evidence chunks (up to 5, across PMIDs)")
                lines.append("")
                for index, item in enumerate(
                    _select_evidence_chunks(evidence), 1
                ):
                    lines.append(
                        f"{index}. **PMID {item.get('pmid')}** — "
                        f"{item.get('source_type')} — "
                        f"`{item.get('chunk_id')}`"
                    )
                    lines.append(
                        f"   > {_truncate(item.get('text', ''), 600)}"
                    )
            else:
                lines.append("- No evidence chunks were returned.")
        else:
            lines.append("No literature result.")
        lines.append("")

        references = _reference_items(literature)
        if references:
            lines.append("## References")
            lines.append("")
            for reference in references:
                title = str(
                    reference.get("title") or "(title unavailable)"
                ).rstrip(".")
                year = reference.get("year") or "n.d."
                doi = reference.get("doi")
                source = reference.get("source_type") or "unknown"
                lines.append(
                    f"- **PMID {reference['pmid']}** ({year}): {title}. "
                    + (f"DOI: {doi}. " if doi else "")
                    + f"Source: {source}."
                )
            lines.append("")

        review = state.get("review_result") or {}
        lines.append("## Review")
        lines.append("")
        if review:
            lines.append(f"- Status: `{review.get('status')}`")
            if review.get("summary"):
                lines.append(f"- Summary: {review.get('summary')}")
            issues = review.get("issues") or []
            if issues:
                lines.append("")
                lines.append("### Issues")
                lines.append("")
                for issue in issues:
                    lines.append(
                        f"- **[{issue.get('severity')}] "
                        f"{issue.get('category')}**: {issue.get('message')}"
                    )
                    action = issue.get("suggested_action")
                    if action:
                        lines.append(f"  - Suggested action: {action}")
                    evidence_items = issue.get("evidence") or []
                    if evidence_items:
                        lines.append(
                            "  - Evidence: "
                            + ", ".join(str(x) for x in evidence_items)
                        )
            else:
                lines.append("- No issues recorded.")
        else:
            lines.append("Review was not run (for example, the task was blocked).")
        lines.append("")

        lines.append("## Errors")
        lines.append("")
        errors = state.get("errors") or []
        if errors:
            for error in errors:
                lines.append(f"- {error}")
        else:
            lines.append("(none)")
        lines.append("")

        lines.append("## Reproducibility")
        lines.append("")
        if dataset_uri:
            lines.append(f"- Dataset: `{dataset_uri}`")
        if dataset_sha:
            lines.append(f"- Dataset SHA256: `{dataset_sha}`")
        if state.get("task_dir"):
            lines.append(f"- Task directory: `{state.get('task_dir')}`")
        provenance_path = _find_artifact(state, "provenance.json")
        if provenance_path:
            lines.append(f"- Provenance: `{provenance_path}`")
            versions = _load_provenance_versions(state)
            if versions:
                lines.append(
                    "- Software versions: "
                    + ", ".join(
                        f"{key}={value}" for key, value in versions.items()
                    )
                )
        lines.append("")

        lines.append("## Limitations")
        lines.append("")
        lines.append(
            "- This is a research prototype for single-cell analysis and "
            "literature evidence review, not a clinical diagnostic system."
        )
        lines.append(
            "- Cells are not biological replicates. Condition-level inference "
            "requires donor/sample-level replication and appropriate "
            "pseudobulk analysis."
        )
        lines.append(
            "- Literature evidence currently comes from PubMed abstracts and "
            "metadata; full text is not included."
        )
        lines.append(
            "- LLM components are used for planning and query generation; "
            "numeric results come from deterministic tools."
        )
        lines.append(
            "- Verbatim evidence extracts may be context, limitations, or "
            "counterexamples rather than direct support; Review relevance "
            "warnings flag extracts that do not mention query gene symbols."
        )
        lines.append("")
        return "\n".join(lines)
