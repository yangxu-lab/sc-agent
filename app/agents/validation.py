"""Validation of SC-MAS analysis plans.

Checks:
- every tool is on the whitelist;
- every parameter set passes the tool's Pydantic schema/range checks;
- ordered prerequisites are satisfied;
- marker groupby columns are available (from the dataset or a prior step).
"""
from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from .errors import PlanValidationError
from .schemas import AnalysisPlan
from ..tools.single_cell.registry import (
    TOOL_REGISTRY,
    allowed_tools,
)


def required_tools(tool_name: str, params: dict[str, Any]) -> tuple[str, ...]:
    """Return tools that must have completed before *tool_name* runs."""
    if tool_name == "filter_cells_and_genes":
        return ("compute_qc_metrics",)
    if tool_name == "select_highly_variable_genes":
        return ("normalize_and_log",)
    if tool_name == "run_pca":
        requirements = ["normalize_and_log"]
        if params.get("use_highly_variable", True):
            requirements.append("select_highly_variable_genes")
        return tuple(requirements)
    if tool_name == "run_neighbors":
        return ("run_pca",)
    if tool_name in {"run_umap", "run_leiden"}:
        return ("run_neighbors",)
    if tool_name == "rank_markers":
        return ("normalize_and_log",)
    return ()


def missing_prerequisites(
    tool_name: str,
    params: dict[str, Any],
    completed: set[str],
    obs_columns: set[str],
) -> list[str]:
    """Return human-readable missing prerequisites for one step."""
    missing = [
        f"tool '{requirement}'"
        for requirement in required_tools(tool_name, params)
        if requirement not in completed
    ]
    if tool_name == "rank_markers":
        groupby = params.get("groupby", "leiden")
        if groupby not in obs_columns:
            missing.append(f"obs column '{groupby}'")
    return missing


def validate_plan(
    plan: AnalysisPlan,
    dataset_summary: dict[str, Any] | None = None,
) -> None:
    """Validate an analysis plan; raise :class:`PlanValidationError` on failure."""
    if not plan.steps:
        raise PlanValidationError("Plan must contain at least one step.")

    obs_columns = {
        str(column["name"])
        for column in (dataset_summary or {}).get("obs_columns", [])
    }
    completed: set[str] = set()

    for index, step in enumerate(plan.steps):
        spec = TOOL_REGISTRY.get(step.tool)
        if spec is None:
            raise PlanValidationError(
                f"Step {index}: unknown tool '{step.tool}'. "
                f"Allowed tools: {', '.join(allowed_tools())}"
            )

        try:
            args = spec.args_model.model_validate(step.params or {})
        except ValidationError as exc:
            raise PlanValidationError(
                f"Step {index} ({step.tool}): invalid parameters: {exc}"
            ) from exc

        params = args.model_dump()
        missing = missing_prerequisites(step.tool, params, completed, obs_columns)
        if missing:
            raise PlanValidationError(
                f"Step {index} ({step.tool}): missing prerequisite(s): "
                f"{', '.join(missing)}."
            )

        completed.add(step.tool)
        if step.tool == "run_leiden":
            obs_columns.add(str(params["key_added"]))


def tool_catalog() -> list[dict[str, Any]]:
    """Build the tool whitelist description passed to the planner LLM."""
    catalog: list[dict[str, Any]] = []
    for name in sorted(TOOL_REGISTRY):
        spec = TOOL_REGISTRY[name]
        catalog.append(
            {
                "name": name,
                "description": spec.description,
                "parameters": spec.args_model.model_json_schema(),
                "default_prerequisites": list(required_tools(name, {})),
            }
        )
    return catalog
