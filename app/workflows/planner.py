"""Workflow-level planning: decide which specialist agents to invoke."""
from __future__ import annotations

import json
import re
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..agents.errors import PlanGenerationError
from ..llm import chat_json

Planner = Callable[[str, str], str]

SYSTEM_PROMPT = """You are the orchestration planner for SC-MAS, a single-cell
multi-agent analysis system.

Decide which agents are needed for the user's request:
- data_only: only single-cell data analysis
- literature_only: only PubMed/literature evidence
- data_and_literature: both
- blocked: cannot proceed because required data or information is missing

Return ONLY a JSON object:
{
  "task_type": "data_only | literature_only | data_and_literature | blocked",
  "data_analysis_request": "clear instruction for the Data Analysis Agent, or null",
  "literature_topic": "concise PubMed topic, or null",
  "missing_information": ["..."],
  "rationale": "short explanation"
}

Rules:
- Do not request literature unless the user asks for published evidence,
  biological background, or interpretation grounded in papers.
- Routine QC/clustering/marker requests are data_only.
- If data analysis is requested, data_analysis_request must contain the data
  part of the request and preserve explicit parameters.
- If literature is requested, literature_topic must be concise and focus on
  genes, cell types, methods, diseases, or mechanisms.
- If the user requests data analysis but dataset_available is false, use
  task_type="blocked" and explain in missing_information.
- Do not invent numbers, PMIDs, or conclusions.
"""


class WorkflowPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_type: Literal[
        "data_only", "literature_only", "data_and_literature", "blocked"
    ]
    data_analysis_request: str | None = None
    literature_topic: str | None = None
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


class WorkflowPlanner:
    """Translate a user request into a routing plan."""

    def __init__(
        self,
        planner: Planner | None = None,
        *,
        model: str | None = None,
        max_attempts: int = 2,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self._planner = planner
        self.model = model
        self.max_attempts = max_attempts

    def _call_planner(self, system_prompt: str, user_prompt: str) -> str:
        if self._planner is not None:
            return self._planner(system_prompt, user_prompt)
        return chat_json(system_prompt, user_prompt, model=self.model)

    def plan(
        self,
        user_query: str,
        dataset_summary: dict[str, Any] | None = None,
        *,
        dataset_available: bool = False,
    ) -> WorkflowPlan:
        if not user_query or not user_query.strip():
            raise ValueError("user_query must not be empty")

        base_prompt = (
            "User request:\n"
            f"{user_query.strip()}\n\n"
            f"Dataset available: {bool(dataset_available)}\n\n"
            "Dataset summary:\n"
            f"{json.dumps(_compact_dataset_context(dataset_summary), ensure_ascii=False, indent=2)}\n\n"
            "Return the workflow plan JSON now."
        )
        last_error: Exception | None = None
        for _ in range(self.max_attempts):
            raw = self._call_planner(SYSTEM_PROMPT, base_prompt)
            try:
                return WorkflowPlan.model_validate_json(
                    _strip_json_fences(raw)
                )
            except Exception as exc:  # noqa: BLE001 - feedback to planner
                last_error = exc
                base_prompt = (
                    "User request:\n"
                    f"{user_query.strip()}\n\n"
                    f"Dataset available: {bool(dataset_available)}\n\n"
                    "Dataset summary:\n"
                    f"{json.dumps(_compact_dataset_context(dataset_summary), ensure_ascii=False, indent=2)}\n\n"
                    "Your previous answer was invalid.\n"
                    f"Previous answer (truncated):\n{raw[:2000]}\n\n"
                    f"Validation error:\n{exc}\n\n"
                    "Return a corrected workflow plan JSON."
                )
        raise PlanGenerationError(
            "Could not produce a valid workflow plan after "
            f"{self.max_attempts} attempt(s). Last error: {last_error}"
        ) from last_error
