"""Streamlit frontend for SC-MAS.

This UI talks to the FastAPI backend over HTTP and does not import backend
agent code directly.
"""
from __future__ import annotations

import os
import time
from typing import Any

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# Local API calls must bypass any environment HTTP proxy.
LOCAL_SESSION = requests.Session()
LOCAL_SESSION.trust_env = False

DEFAULT_API_URL = os.getenv("SCMAS_API_URL", "http://127.0.0.1:8000").rstrip("/")
TERMINAL_STATUSES = {
    "completed",
    "completed_with_issues",
    "blocked",
    "failed",
}


def _detail(response: requests.Response) -> str:
    try:
        payload = response.json()
        if isinstance(payload, dict) and payload.get("detail"):
            return str(payload["detail"])
    except ValueError:
        pass
    return response.text


def create_task(
    api_base: str, query: str, uploaded: Any | None
) -> dict[str, Any]:
    files = None
    if uploaded is not None:
        files = {
            "file": (
                uploaded.name,
                uploaded.getvalue(),
                "application/octet-stream",
            )
        }
    response = LOCAL_SESSION.post(
        f"{api_base}/tasks",
        data={"user_query": query},
        files=files,
        timeout=180,
    )
    if response.status_code >= 400:
        raise RuntimeError(_detail(response))
    return response.json()


def get_task(api_base: str, task_id: str) -> dict[str, Any]:
    response = LOCAL_SESSION.get(f"{api_base}/tasks/{task_id}", timeout=30)
    if response.status_code >= 400:
        raise RuntimeError(_detail(response))
    return response.json()


def poll_task(api_base: str, task_id: str) -> dict[str, Any] | None:
    deadline = time.time() + 30 * 60
    with st.status("Running SC-MAS workflow...", expanded=True) as status_box:
        while time.time() < deadline:
            try:
                task = get_task(api_base, task_id)
            except Exception as exc:  # noqa: BLE001 - shown in UI
                status_box.update(label="Task polling failed", state="error")
                st.error(f"Could not fetch task status: {exc}")
                return None

            status = str(task.get("status") or "unknown")
            if status in TERMINAL_STATUSES:
                state = (
                    "complete"
                    if status in {"completed", "completed_with_issues"}
                    else "error"
                )
                status_box.update(
                    label=f"Task finished: {status}", state=state
                )
                return task

            status_box.update(
                label=f"Task status: {status}", state="running"
            )
            time.sleep(2)

    status_box.update(label="Timed out waiting for task", state="error")
    st.error("Timed out waiting for the task to finish.")
    return None


def _strip_figures_section(text: str) -> str:
    lines: list[str] = []
    skipping = False
    for line in text.splitlines():
        if line.strip() == "## Figures":
            skipping = True
            continue
        if skipping and line.startswith("## "):
            skipping = False
        if not skipping:
            lines.append(line)
    return "\n".join(lines)


def render_task(api_base: str, task: dict[str, Any]) -> None:
    status = task.get("status")
    st.subheader("Task")
    st.write(f"**Task ID:** `{task.get('task_id')}`")
    st.write(f"**Status:** `{status}`")
    if task.get("error"):
        st.error(task["error"])
    elif status == "blocked":
        st.warning("The workflow was blocked; see the report for details.")
    elif status == "completed_with_issues":
        st.warning("The workflow completed with review issues.")

    state = task.get("state") or {}
    errors = state.get("errors") or []
    if errors:
        st.error("Workflow errors: " + "; ".join(str(e) for e in errors))

    plan = state.get("workflow_plan") or {}
    with st.expander("Workflow plan", expanded=True):
        if plan:
            st.write(f"**Task type:** `{plan.get('task_type')}`")
            st.write(
                f"**Data analysis request:** "
                f"{plan.get('data_analysis_request')}"
            )
            st.write(
                f"**Literature topic:** {plan.get('literature_topic')}"
            )
            missing = plan.get("missing_information") or []
            if missing:
                st.warning("Missing information: " + "; ".join(map(str, missing)))
            if plan.get("rationale"):
                st.caption(plan["rationale"])
        else:
            st.write("No workflow plan (blocked before planning).")

    review = state.get("review_result") or {}
    with st.expander("Review", expanded=True):
        if review:
            review_status = review.get("status")
            summary = review.get("summary") or review_status
            if review_status == "passed":
                st.success(summary)
            elif review_status == "blocked":
                st.error(summary)
            else:
                st.warning(summary)
            for issue in review.get("issues") or []:
                st.write(
                    f"- **[{issue.get('severity')}] "
                    f"{issue.get('category')}**: {issue.get('message')}"
                )
                if issue.get("suggested_action"):
                    st.caption(issue["suggested_action"])
        else:
            st.write("Review was not run.")

    analysis = state.get("analysis_result") or {}
    with st.expander("Data analysis", expanded=False):
        if analysis:
            st.write(f"**Status:** `{analysis.get('status')}`")
            data_plan = analysis.get("plan") or {}
            if data_plan.get("goal"):
                st.write(data_plan["goal"])
            for step in data_plan.get("steps") or []:
                st.write(
                    f"- **{step.get('tool')}**: {step.get('reason') or ''}"
                )
            st.caption(
                "Step summaries and artifact paths are in the full report "
                "and the raw state below."
            )
        else:
            st.write("No data analysis result.")

    literature = state.get("literature_result") or {}
    with st.expander("Literature evidence", expanded=False):
        if literature:
            st.write(f"**Query:** `{literature.get('query')}`")
            st.write(
                "**PMIDs:** "
                + (", ".join(literature.get("pmids", [])) or "(none)")
            )
            retrieved_pmids = literature.get("retrieved_pmids") or []
            if retrieved_pmids:
                st.caption(
                    f"Retrieved candidates: {len(retrieved_pmids)} PMIDs; "
                    f"selected for evidence: "
                    f"{len(literature.get('pmids') or [])}"
                )
            claims = literature.get("claims") or []
            if claims:
                st.markdown("**Verbatim evidence extracts**")
                for claim in claims:
                    st.write(
                        f"- {claim.get('text')} — PMID "
                        f"{claim.get('pmid')} "
                        f"(`{claim.get('chunk_id')}`)"
                    )
            for item in (literature.get("evidence") or [])[:5]:
                st.markdown(
                    f"**PMID {item.get('pmid')}** — "
                    f"{item.get('source_type')} — "
                    f"`{item.get('chunk_id')}`"
                )
                st.caption((item.get("text") or "")[:600])
        else:
            st.write("No literature result.")

    figures = task.get("figures") or []
    if figures:
        st.subheader("Figures")
        for figure in figures:
            try:
                response = LOCAL_SESSION.get(
                    f"{api_base}{figure['url']}", timeout=30
                )
                response.raise_for_status()
                st.image(
                    response.content,
                    caption=figure["name"],
                    use_container_width=True,
                )
            except Exception as exc:  # noqa: BLE001 - shown in UI
                st.warning(f"Could not load figure {figure['name']}: {exc}")

    report_url = task.get("report_url")
    if report_url:
        try:
            response = LOCAL_SESSION.get(f"{api_base}{report_url}", timeout=30)
            response.raise_for_status()
            report_text = response.text
            st.subheader("Report")
            st.download_button(
                "Download Markdown report",
                data=report_text,
                file_name=f"{task.get('task_id')}.md",
                mime="text/markdown",
            )
            with st.expander("Full report"):
                st.markdown(_strip_figures_section(report_text))
        except Exception as exc:  # noqa: BLE001 - shown in UI
            st.warning(f"Could not load report: {exc}")

    with st.expander("Raw workflow state"):
        st.json(state)


def main() -> None:
    st.set_page_config(page_title="SC-MAS", layout="wide")
    st.title("SC-MAS")
    st.caption(
        "Single-cell multi-agent analysis + PubMed evidence review. "
        "Research prototype, not a clinical diagnostic system."
    )

    with st.sidebar:
        api_base = st.text_input(
            "API URL", value=DEFAULT_API_URL
        ).rstrip("/")
        if st.button("Check API"):
            try:
                response = LOCAL_SESSION.get(f"{api_base}/health", timeout=5)
                response.raise_for_status()
                st.success("API reachable")
            except Exception as exc:  # noqa: BLE001 - shown in UI
                st.error(f"API not reachable: {exc}")
        st.caption(
            "Start the API with: "
            "`uvicorn app.backend.main:app --port 8000`"
        )
        st.caption("Upload limit: 500 MB.")

    with st.form("scmas_form"):
        uploaded = st.file_uploader(
            "Upload .h5ad (optional for literature-only tasks)",
            type=["h5ad"],
        )
        query = st.text_area(
            "Analysis request",
            height=160,
            placeholder=(
                "Run QC, normalization, Leiden clustering, and T-cell marker "
                "analysis on the PBMC dataset, and check the literature for "
                "evidence that CD3D and CD3E are T-cell markers."
            ),
        )
        submitted = st.form_submit_button("Run SC-MAS")

    if submitted:
        if not query.strip():
            st.error("Please enter an analysis request.")
        else:
            try:
                created = create_task(api_base, query, uploaded)
            except Exception as exc:  # noqa: BLE001 - shown in UI
                st.error(f"Could not create task: {exc}")
            else:
                st.session_state.task_id = created["task_id"]
                st.session_state.task_data = None
                st.rerun()

    task_id = st.session_state.get("task_id")
    task_data = st.session_state.get("task_data")

    if task_id and task_data is None:
        task = poll_task(api_base, task_id)
        if task is not None:
            st.session_state.task_data = task
            st.rerun()
    elif task_data:
        render_task(api_base, task_data)
        if st.button("Start new analysis"):
            st.session_state.task_id = None
            st.session_state.task_data = None
            st.rerun()


if __name__ == "__main__":
    main()
