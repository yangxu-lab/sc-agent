"""Data Analysis Agent for SC-MAS.

Two phases:

1. ``plan``: the LLM translates a natural-language request into a validated
   ``AnalysisPlan`` (tool names and parameters only). It does not compute
   numbers.
2. ``execute``: deterministic single-cell tools run against a working AnnData
   object in the order of the plan. The LLM is not called during execution.

The dataset itself is never embedded in the plan or result; only paths and
compact summaries are stored.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

import anndata as ad

from ..llm import chat_json
from ..tools.single_cell import get_history, inspect_adata
from ..tools.single_cell.registry import get_tool
from .errors import PlanGenerationError, ToolExecutionError
from .schemas import AnalysisPlan, AnalysisResult, ToolStepResult
from .validation import missing_prerequisites, tool_catalog, validate_plan

Planner = Callable[[str, str], str]

SYSTEM_PROMPT = """You are the planning module of SC-MAS's Data Analysis Agent.

Your only job is to turn a user's single-cell analysis request into a strict,
ordered execution plan. You must not compute, estimate, or invent numeric
results: the listed deterministic tools do all computation.

Return ONLY a JSON object. No markdown fences, no code, no prose outside JSON.

Required JSON shape:
{
  "goal": "one-sentence analysis goal",
  "steps": [
    {"tool": "<allowed tool name>", "params": {...}, "reason": "short reason"}
  ],
  "notes": "optional"
}

Rules:
- Use only tools in the provided whitelist.
- Steps execute in order and mutate one batch of AnnData in memory.
- Respect all prerequisites shown for each tool.
- Use the dataset metadata (dimensions, obs/var columns, X format) to choose
  valid parameters.
- Follow explicit user-specified parameter values; otherwise use the defaults.
- To rank markers by a clustering, run run_leiden first and use its key_added
  as rank_markers.groupby.
- Do not call rank_markers with a groupby column that neither exists in the
  dataset nor is created by an earlier plan step.
- Do not output code.
"""


def _strip_json_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


class DataAnalysisAgent:
    """Plan and execute single-cell analyses using whitelisted tools."""

    def __init__(
        self,
        planner: Planner | None = None,
        *,
        model: str | None = None,
        max_plan_attempts: int = 2,
    ) -> None:
        if max_plan_attempts < 1:
            raise ValueError("max_plan_attempts must be >= 1")
        self._planner = planner
        self.model = model
        self.max_plan_attempts = max_plan_attempts

    def _call_planner(self, system_prompt: str, user_prompt: str) -> str:
        if self._planner is not None:
            return self._planner(system_prompt, user_prompt)
        return chat_json(system_prompt, user_prompt, model=self.model)

    @staticmethod
    def _build_user_prompt(
        query: str, dataset_summary: dict[str, Any]
    ) -> str:
        return (
            "User request:\n"
            f"{query.strip()}\n\n"
            "Dataset summary:\n"
            f"{json.dumps(dataset_summary, ensure_ascii=False, indent=2)}\n\n"
            "Allowed tools (name, description, parameter JSON schema, default "
            "prerequisites):\n"
            f"{json.dumps(tool_catalog(), ensure_ascii=False, indent=2)}\n\n"
            "Return the plan JSON now."
        )

    def plan(
        self, query: str, dataset_summary: dict[str, Any]
    ) -> AnalysisPlan:
        """Ask the LLM for a plan; validate it and retry on rejection."""
        if not query or not query.strip():
            raise ValueError("query must not be empty")

        base_prompt = self._build_user_prompt(query, dataset_summary)
        last_error: Exception | None = None

        for _ in range(self.max_plan_attempts):
            raw = self._call_planner(SYSTEM_PROMPT, base_prompt)
            try:
                plan = AnalysisPlan.model_validate_json(
                    _strip_json_fences(raw)
                )
                validate_plan(plan, dataset_summary)
                return plan
            except Exception as exc:  # noqa: BLE001 - reported back to planner
                last_error = exc
                base_prompt = (
                    self._build_user_prompt(query, dataset_summary)
                    + "\n\nYour previous answer was invalid.\n"
                    + "Previous answer (truncated to 2000 chars):\n"
                    + f"{raw[:2000]}\n\n"
                    + "Validation error:\n"
                    + f"{exc}\n\n"
                    + "Return a corrected JSON plan that obeys the schema and "
                    + "all prerequisites."
                )

        raise PlanGenerationError(
            "Could not produce a valid analysis plan after "
            f"{self.max_plan_attempts} attempt(s). Last error: {last_error}"
        ) from last_error

    def execute(
        self,
        plan: AnalysisPlan,
        dataset_path: str | Path,
        output_dir: str | Path,
        *,
        dataset_summary: dict[str, Any] | None = None,
    ) -> AnalysisResult:
        """Execute a validated plan deterministically against an .h5ad file."""
        dataset_path = str(dataset_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            adata = ad.read_h5ad(dataset_path)
        except Exception as exc:  # noqa: BLE001 - surfaced in result
            return AnalysisResult(
                status="failed",
                dataset_path=dataset_path,
                plan=plan,
                error=f"Failed to load dataset: {exc}",
            )

        summary = (
            dataset_summary
            if dataset_summary is not None
            else inspect_adata(adata)
        )
        try:
            validate_plan(plan, summary)
        except Exception as exc:  # noqa: BLE001 - surfaced in result
            return AnalysisResult(
                status="failed",
                dataset_path=dataset_path,
                plan=plan,
                error=f"Plan validation failed: {exc}",
            )

        plan_path = output_dir / "plan.json"
        plan_path.write_text(plan.model_dump_json(indent=2))
        artifacts: list[str] = [str(plan_path)]
        completed: set[str] = set()
        step_results: list[ToolStepResult] = []

        for index, step in enumerate(plan.steps):
            spec = get_tool(step.tool)
            try:
                args = spec.args_model.model_validate(step.params or {})
                params = args.model_dump()
                missing = missing_prerequisites(
                    step.tool, params, completed, set(adata.obs.columns)
                )
                if missing:
                    raise ToolExecutionError(
                        "missing prerequisite(s): " + ", ".join(missing)
                    )

                if step.tool == "inspect_dataset":
                    summary_result = spec.func(adata, **params)
                    step_artifacts: list[str] = []
                elif spec.returns_dataframe:
                    table = spec.func(adata, **params)
                    safe_group = re.sub(
                        r"[^A-Za-z0-9_.-]+",
                        "_",
                        str(params.get("groupby", "group")),
                    )
                    artifact = output_dir / (
                        f"markers_{index:02d}_{safe_group}_"
                        f"{params.get('method', 'method')}.csv"
                    )
                    table.to_csv(artifact, index=False)
                    history = get_history(adata)
                    summary_result = (
                        dict(history[-1]["summary"]) if history else {}
                    )
                    summary_result["artifact_path"] = str(artifact)
                    summary_result["n_rows"] = int(len(table))
                    step_artifacts = [str(artifact)]
                    artifacts.append(str(artifact))
                else:
                    summary_result = spec.func(adata, **params)
                    step_artifacts = []

                step_results.append(
                    ToolStepResult(
                        tool=step.tool,
                        params=params,
                        summary=summary_result,
                        artifacts=step_artifacts,
                        reason=step.reason,
                    )
                )
                completed.add(step.tool)
            except Exception as exc:  # noqa: BLE001 - surfaced in result
                return AnalysisResult(
                    status="failed",
                    dataset_path=dataset_path,
                    plan=plan,
                    step_results=step_results,
                    artifacts=artifacts,
                    error=f"Step {index} ({step.tool}) failed: {exc}",
                )

        processed_path = output_dir / "processed.h5ad"
        adata.write_h5ad(processed_path, compression="gzip")
        provenance_path = output_dir / "provenance.json"
        provenance_path.write_text(
            json.dumps(
                get_history(adata), ensure_ascii=False, indent=2, default=str
            )
        )
        artifacts.extend([str(processed_path), str(provenance_path)])

        result_path = output_dir / "result.json"
        artifacts.append(str(result_path))
        result = AnalysisResult(
            status="success",
            dataset_path=dataset_path,
            plan=plan,
            step_results=step_results,
            artifacts=artifacts,
        )
        result_path.write_text(result.model_dump_json(indent=2))
        return result

    def analyze(
        self,
        query: str,
        dataset_path: str | Path,
        output_dir: str | Path,
    ) -> AnalysisResult:
        """Convenience wrapper: inspect -> plan -> execute."""
        adata = ad.read_h5ad(dataset_path)
        summary = inspect_adata(adata)
        plan = self.plan(query, summary)
        return self.execute(
            plan, dataset_path, output_dir, dataset_summary=summary
        )
