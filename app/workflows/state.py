"""Lightweight workflow state for SC-MAS (no AnnData / large matrices)."""
from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class WorkflowState(TypedDict, total=False):
    task_id: str
    user_query: str
    dataset_id: str | None
    dataset_uri: str | None
    data_schema: dict[str, Any]

    workflow_plan: dict[str, Any] | None
    analysis_plan: dict[str, Any] | None
    analysis_result: dict[str, Any] | None
    literature_result: dict[str, Any] | None
    review_result: dict[str, Any] | None

    messages: Annotated[list[dict[str, Any]], operator.add]
    errors: Annotated[list[str], operator.add]

    status: str
    retry_count: int
    task_dir: str
    report_path: str | None

    requires_data: bool
    requires_literature: bool
    data_analysis_done: bool
    literature_search_done: bool
