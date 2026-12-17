"""Single-agent baseline for SC-MAS ablation.

One LLM planning call produces both a data-analysis plan and a PubMed query
plan. Execution still uses the same deterministic tools and evidence pipeline
as the multi-agent workflow, but there is no separate orchestrator, data
planning agent, literature planning agent, or Review agent.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Callable, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from ..agents.data_analysis_agent import DataAnalysisAgent
from ..agents.errors import PlanGenerationError, PlanValidationError
from ..agents.literature_agent import (
    LiteratureAgent,
    LiteratureQueryPlan,
    LiteratureResult,
)
from ..agents.report_generator import ReportGenerator
from ..agents.schemas import AnalysisPlan, AnalysisResult
from ..agents.validation import tool_catalog, validate_plan
from ..llm import chat_json
from ..tools.single_cell import inspect_h5ad

PROJECT_ROOT = Path(__file__).resolve().parents[2]

Planner = Callable[[str, str], str]

SYSTEM_PROMPT = """You are the single planning agent for SC-MAS, a single-cell
analysis and PubMed evidence system.

Decide which work is needed:
- data_only: only single-cell data analysis
- literature_only: only PubMed/literature evidence
- data_and_literature: both
- blocked: required data or information is missing

Return ONLY a JSON object with this shape:
{
  "task_type": "data_only | literature_only | data_and_literature | blocked",
  "data_analysis_request": "clear instruction for the data plan, or null",
  "data_plan": {
    "goal": "one-sentence data-analysis goal",
    "steps": [
      {"tool": "<allowed tool>", "params": {...}, "reason": "short reason"}
    ],
    "notes": "optional"
  } or null,
  "literature_topic": "concise PubMed topic, or null",
  "literature_query": {
    "query": "PubMed query string",
    "rationale": "why this query",
    "keywords": ["key term"]
  } or null,
  "missing_information": ["..."],
  "rationale": "short explanation"
}

Rules:
- data_plan is required for data_only and data_and_literature; otherwise null.
- literature_query is required for literature_only and data_and_literature;
  otherwise null.
- Do not request literature unless the user asks for published evidence,
  biological background, or interpretation grounded in papers.
- Routine QC/clustering/marker requests are data_only.
- If data analysis is requested but dataset_available is false, use
  task_type="blocked" and explain in missing_information.
- The data_plan must use only tools in the provided whitelist, respect all
  prerequisites, and preserve explicit user parameters.
- To rank markers by a clustering, run run_leiden first and use its key_added
  as rank_markers.groupby. Never use a groupby column that neither exists nor
  is produced by an earlier step.
- The literature_query must be a PubMed query. Use field tags such as [tiab]
  where helpful.
- Do not create PMIDs, DOIs, citations, numeric results, or findings.
- Do not output code or prose outside the JSON object.
"""


class SingleAgentPlan(BaseModel):
    """Combined planning output for the single-agent baseline."""

    model_config = ConfigDict(extra="forbid")

    task_type: Literal[
        "data_only", "literature_only", "data_and_literature", "blocked"
    ]
    data_analysis_request: str | None = None
    data_plan: AnalysisPlan | None = None
    literature_topic: str | None = None
    literature_query: LiteratureQueryPlan | None = None
    missing_information: list[str] = Field(default_factory=list)
    rationale: str | None = None


def _strip_json_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _compact_dataset_context(
    dataset_summary: dict[str, Any] | None,
) -> dict[str, Any]:
    if not dataset_summary:
        return {}
    return {
        "n_obs": dataset_summary.get("n_obs"),
        "n_vars": dataset_summary.get("n_vars"),
        "obs_columns": [
            item.get("name")
            for item in dataset_summary.get("obs_columns", []) or []
            if isinstance(item, dict)
        ],
        "var_columns": [
            item.get("name")
            for item in dataset_summary.get("var_columns", []) or []
            if isinstance(item, dict)
        ],
        "warnings": dataset_summary.get("warnings", []) or [],
    }


def _file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class SingleAgentWorkflow:
    """One planning call; deterministic execution; no Review agent."""

    def __init__(
        self,
        *,
        planner: Planner | None = None,
        data_agent: DataAnalysisAgent | None = None,
        literature_agent: LiteratureAgent | None = None,
        report_generator: ReportGenerator | None = None,
        artifacts_root: str | Path | None = None,
        reports_root: str | Path | None = None,
        literature_retmax: int = 20,
        literature_top_k: int = 5,
        max_plan_attempts: int = 2,
    ) -> None:
        if max_plan_attempts < 1:
            raise ValueError("max_plan_attempts must be >= 1")
        self._planner = planner
        self.data_agent = data_agent or DataAnalysisAgent()
        if literature_agent is None:
            from ..rag import build_default_retriever

            literature_agent = LiteratureAgent(
                retriever_factory=build_default_retriever
            )
        self.literature_agent = literature_agent
        self.artifacts_root = Path(
            artifacts_root
            or PROJECT_ROOT / "data" / "processed" / "workflows"
        )
        self.reports_root = Path(reports_root or PROJECT_ROOT / "reports")
        self.artifacts_root.mkdir(parents=True, exist_ok=True)
        self.reports_root.mkdir(parents=True, exist_ok=True)
        self.report_generator = report_generator or ReportGenerator(
            self.reports_root
        )
        self.literature_retmax = literature_retmax
        self.literature_top_k = literature_top_k
        self.max_plan_attempts = max_plan_attempts

    def _call_planner(self, system_prompt: str, user_prompt: str) -> str:
        if self._planner is not None:
            return self._planner(system_prompt, user_prompt)
        return chat_json(system_prompt, user_prompt)

    @staticmethod
    def _build_user_prompt(
        user_query: str,
        dataset_summary: dict[str, Any],
        dataset_available: bool,
    ) -> str:
        return (
            "User request:\n"
            f"{user_query.strip()}\n\n"
            f"Dataset available: {bool(dataset_available)}\n\n"
            "Dataset summary:\n"
            f"{json.dumps(_compact_dataset_context(dataset_summary), ensure_ascii=False, indent=2)}\n\n"
            "Allowed data-analysis tools (name, description, parameter JSON "
            "schema, default prerequisites):\n"
            f"{json.dumps(tool_catalog(), ensure_ascii=False, indent=2)}\n\n"
            "Return the single-agent planning JSON now."
        )

    @staticmethod
    def _normalize_plan(
        plan: SingleAgentPlan,
        dataset_summary: dict[str, Any],
        dataset_available: bool,
    ) -> SingleAgentPlan:
        requires_data = plan.task_type in {
            "data_only",
            "data_and_literature",
        }
        requires_literature = plan.task_type in {
            "literature_only",
            "data_and_literature",
        }
        if plan.task_type == "blocked":
            return plan

        if requires_data and not dataset_available:
            missing = list(plan.missing_information)
            missing.append(
                "No dataset_uri was provided for the requested data analysis."
            )
            return plan.model_copy(
                update={
                    "task_type": "blocked",
                    "missing_information": missing,
                }
            )
        if requires_data and plan.data_plan is None:
            raise PlanValidationError(
                "data_plan is required for a data analysis task."
            )
        if requires_literature and plan.literature_query is None:
            raise PlanValidationError(
                "literature_query is required for a literature task."
            )
        if requires_data:
            validate_plan(plan.data_plan, dataset_summary)
        return plan

    def plan(
        self,
        user_query: str,
        dataset_summary: dict[str, Any],
        *,
        dataset_available: bool = False,
    ) -> SingleAgentPlan:
        if not user_query or not user_query.strip():
            raise ValueError("user_query must not be empty")
        base_prompt = self._build_user_prompt(
            user_query, dataset_summary, dataset_available
        )
        last_error: Exception | None = None
        for _ in range(self.max_plan_attempts):
            raw = self._call_planner(SYSTEM_PROMPT, base_prompt)
            try:
                plan = SingleAgentPlan.model_validate_json(
                    _strip_json_fences(raw)
                )
                return self._normalize_plan(
                    plan, dataset_summary, dataset_available
                )
            except Exception as exc:  # noqa: BLE001 - feedback to planner
                last_error = exc
                base_prompt = (
                    self._build_user_prompt(
                        user_query, dataset_summary, dataset_available
                    )
                    + "\n\nYour previous answer was invalid.\n"
                    + "Previous answer (truncated to 2000 chars):\n"
                    + f"{raw[:2000]}\n\n"
                    + "Validation error:\n"
                    + f"{exc}\n\n"
                    + "Return a corrected JSON plan that obeys the schema, "
                    + "the data-plan prerequisites, and the task-type rules."
                )
        raise PlanGenerationError(
            "Could not produce a valid single-agent plan after "
            f"{self.max_plan_attempts} attempt(s). Last error: {last_error}"
        ) from last_error

    @staticmethod
    def _build_state(
        *,
        task_id: str,
        user_query: str,
        dataset_path: Path | None,
        data_schema: dict[str, Any],
        plan: SingleAgentPlan | None,
        analysis_result: AnalysisResult | None,
        literature_result: LiteratureResult | None,
        errors: list[str],
        status: str,
        task_dir: Path,
    ) -> dict[str, Any]:
        requires_data = bool(
            plan
            and plan.task_type in {"data_only", "data_and_literature"}
        )
        requires_literature = bool(
            plan
            and plan.task_type
            in {"literature_only", "data_and_literature"}
        )
        workflow_plan = {
            "task_type": plan.task_type if plan else "blocked",
            "data_analysis_request": (
                plan.data_analysis_request
                if plan and plan.data_analysis_request
                else (
                    plan.data_plan.goal
                    if plan and plan.data_plan is not None
                    else None
                )
            ),
            "literature_topic": (
                plan.literature_topic if plan else None
            ),
            "missing_information": (
                plan.missing_information if plan else []
            ),
            "rationale": plan.rationale if plan else None,
        }
        return {
            "task_id": task_id,
            "user_query": user_query,
            "dataset_id": dataset_path.stem if dataset_path else None,
            "dataset_uri": str(dataset_path) if dataset_path else None,
            "data_schema": data_schema,
            "workflow_plan": workflow_plan,
            "analysis_plan": (
                plan.data_plan.model_dump(mode="json")
                if plan and plan.data_plan is not None
                else None
            ),
            "analysis_result": (
                analysis_result.model_dump(mode="json")
                if analysis_result is not None
                else None
            ),
            "literature_result": (
                literature_result.model_dump(mode="json")
                if literature_result is not None
                else None
            ),
            "review_result": {
                "status": "not_run",
                "issues": [],
                "summary": (
                    "Single-agent baseline: no separate Review agent."
                ),
                "revision_target": "none",
            },
            "messages": [
                {
                    "role": "system",
                    "content": "Single-agent workflow finished.",
                }
            ],
            "errors": errors,
            "status": status,
            "retry_count": 0,
            "task_dir": str(task_dir),
            "report_path": None,
            "requires_data": requires_data,
            "requires_literature": requires_literature,
            "data_analysis_done": analysis_result is not None,
            "literature_search_done": literature_result is not None,
        }

    def _finalize(
        self, state: dict[str, Any], task_dir: Path
    ) -> dict[str, Any]:
        report_path = self.report_generator.generate(state)
        state["report_path"] = str(report_path)
        (task_dir / "workflow_state.json").write_text(
            json.dumps(
                state, ensure_ascii=False, indent=2, default=str
            ),
            encoding="utf-8",
        )
        return state

    def run(
        self,
        user_query: str,
        *,
        dataset_uri: str | Path | None = None,
        task_id: str | None = None,
        task_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        if not user_query or not user_query.strip():
            raise ValueError("user_query must not be empty")

        task_id = task_id or uuid4().hex[:12]
        if task_dir is None:
            task_dir = self.artifacts_root / task_id
        task_dir = Path(task_dir)
        task_dir.mkdir(parents=True, exist_ok=True)

        dataset_path = Path(dataset_uri) if dataset_uri else None
        data_schema: dict[str, Any] = {}
        errors: list[str] = []

        if dataset_path is not None:
            try:
                data_schema = inspect_h5ad(dataset_path)
                data_schema["file_sha256"] = _file_sha256(dataset_path)
                data_schema["file_size_bytes"] = dataset_path.stat().st_size
            except Exception as exc:  # noqa: BLE001 - surfaced in state
                errors.append(f"Dataset inspection failed: {exc}")
                state = self._build_state(
                    task_id=task_id,
                    user_query=user_query,
                    dataset_path=dataset_path,
                    data_schema={},
                    plan=None,
                    analysis_result=None,
                    literature_result=None,
                    errors=errors,
                    status="blocked",
                    task_dir=task_dir,
                )
                return self._finalize(state, task_dir)

        try:
            plan = self.plan(
                user_query,
                data_schema,
                dataset_available=dataset_path is not None,
            )
        except Exception as exc:  # noqa: BLE001 - surfaced in state
            errors.append(f"Single-agent planning failed: {exc}")
            state = self._build_state(
                task_id=task_id,
                user_query=user_query,
                dataset_path=dataset_path,
                data_schema=data_schema,
                plan=None,
                analysis_result=None,
                literature_result=None,
                errors=errors,
                status="blocked",
                task_dir=task_dir,
            )
            return self._finalize(state, task_dir)

        (task_dir / "single_agent_plan.json").write_text(
            plan.model_dump_json(indent=2), encoding="utf-8"
        )

        if plan.task_type == "blocked":
            if plan.missing_information:
                errors.extend(plan.missing_information)
            else:
                errors.append(
                    "Single-agent planner returned a blocked task."
                )
            state = self._build_state(
                task_id=task_id,
                user_query=user_query,
                dataset_path=dataset_path,
                data_schema=data_schema,
                plan=plan,
                analysis_result=None,
                literature_result=None,
                errors=errors,
                status="blocked",
                task_dir=task_dir,
            )
            return self._finalize(state, task_dir)

        analysis_result: AnalysisResult | None = None
        literature_result: LiteratureResult | None = None

        if (
            plan.data_plan is not None
            and plan.task_type in {"data_only", "data_and_literature"}
        ):
            try:
                analysis_result = self.data_agent.execute(
                    plan.data_plan,
                    dataset_path,
                    task_dir,
                    dataset_summary=data_schema,
                )
                if analysis_result.status != "success":
                    errors.append(
                        f"Data analysis failed: {analysis_result.error}"
                    )
            except Exception as exc:  # noqa: BLE001 - surfaced in state
                errors.append(f"Data analysis failed: {exc}")

        if (
            plan.literature_query is not None
            and plan.task_type
            in {"literature_only", "data_and_literature"}
        ):
            topic = plan.literature_topic or user_query
            try:
                literature_result = self.literature_agent.search(
                    topic,
                    retmax=self.literature_retmax,
                    top_k=self.literature_top_k,
                    query_plan=plan.literature_query,
                )
            except Exception as exc:  # noqa: BLE001 - surfaced in state
                errors.append(f"Literature search failed: {exc}")

        state = self._build_state(
            task_id=task_id,
            user_query=user_query,
            dataset_path=dataset_path,
            data_schema=data_schema,
            plan=plan,
            analysis_result=analysis_result,
            literature_result=literature_result,
            errors=errors,
            status=(
                "completed_with_issues" if errors else "completed"
            ),
            task_dir=task_dir,
        )
        return self._finalize(state, task_dir)
