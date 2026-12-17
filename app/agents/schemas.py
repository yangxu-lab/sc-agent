"""Pydantic schemas for SC-MAS analysis plans and results."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class PlanStep(BaseModel):
    """One whitelisted tool call inside an analysis plan."""

    model_config = ConfigDict(extra="forbid")

    tool: str = Field(min_length=1)
    params: dict[str, Any] = Field(default_factory=dict)
    reason: str | None = None


class AnalysisPlan(BaseModel):
    """A structured, reviewable plan produced from a natural-language request."""

    model_config = ConfigDict(extra="forbid")

    goal: str = Field(min_length=1)
    steps: list[PlanStep] = Field(min_length=1)
    notes: str | None = None


class ToolStepResult(BaseModel):
    """Compact result for one executed plan step."""

    model_config = ConfigDict(extra="forbid")

    tool: str
    params: dict[str, Any]
    summary: dict[str, Any]
    artifacts: list[str] = Field(default_factory=list)
    reason: str | None = None


class AnalysisResult(BaseModel):
    """Structured result returned by the Data Analysis Agent."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["success", "failed"]
    dataset_path: str
    plan: AnalysisPlan
    step_results: list[ToolStepResult] = Field(default_factory=list)
    artifacts: list[str] = Field(default_factory=list)
    error: str | None = None
