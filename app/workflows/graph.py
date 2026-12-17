"""LangGraph orchestration for SC-MAS.

Flow:
  inspect_request -> (inspect_dataset) -> plan_task
  plan_task routes to data and/or literature agents
  review_results -> (revise_or_retry -> target node) -> generate_report
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from langgraph.graph import END, START, StateGraph

from ..agents.data_analysis_agent import DataAnalysisAgent
from ..agents.literature_agent import LiteratureAgent
from ..agents.report_generator import ReportGenerator
from ..agents.review_agent import ReviewAgent
from . import nodes
from .planner import WorkflowPlanner
from .state import WorkflowState

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class SCMASWorkflow:
    """Compiled LangGraph workflow with injectable agents (for tests)."""

    def __init__(
        self,
        *,
        workflow_planner: WorkflowPlanner | None = None,
        data_agent: DataAnalysisAgent | None = None,
        literature_agent: LiteratureAgent | None = None,
        review_agent: ReviewAgent | None = None,
        report_generator: ReportGenerator | None = None,
        artifacts_root: str | Path | None = None,
        reports_root: str | Path | None = None,
        literature_retmax: int = 20,
        literature_top_k: int = 5,
        max_retries: int = 1,
        review_enabled: bool = True,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")

        self.review_enabled = review_enabled
        self.artifacts_root = Path(
            artifacts_root
            or PROJECT_ROOT / "data" / "processed" / "workflows"
        )
        self.reports_root = Path(reports_root or PROJECT_ROOT / "reports")
        self.artifacts_root.mkdir(parents=True, exist_ok=True)
        self.reports_root.mkdir(parents=True, exist_ok=True)

        self.workflow_planner = workflow_planner or WorkflowPlanner()
        self.data_agent = data_agent or DataAnalysisAgent()
        if literature_agent is None:
            from ..rag import build_default_retriever

            literature_agent = LiteratureAgent(
                retriever_factory=build_default_retriever
            )
        self.literature_agent = literature_agent
        self.review_agent = review_agent or ReviewAgent()
        self.report_generator = report_generator or ReportGenerator(
            self.reports_root
        )
        self.max_retries = max_retries

        self.runtime = nodes.WorkflowRuntime(
            planner=self.workflow_planner,
            data_agent=self.data_agent,
            literature_agent=self.literature_agent,
            review_agent=self.review_agent,
            report_generator=self.report_generator,
            artifacts_root=self.artifacts_root,
            reports_root=self.reports_root,
            literature_retmax=literature_retmax,
            literature_top_k=literature_top_k,
            max_retries=max_retries,
            review_enabled=review_enabled,
        )
        self.graph = self._build_graph()
        self.app = self.graph.compile()

    def _wrap(
        self, node_function: Callable[[WorkflowState, nodes.WorkflowRuntime], dict[str, Any]]
    ) -> Callable[[WorkflowState], dict[str, Any]]:
        runtime = self.runtime

        def node(state: WorkflowState) -> dict[str, Any]:
            return node_function(state, runtime)

        node.__name__ = node_function.__name__
        return node

    def _after_inspect_request(self, state: WorkflowState) -> str:
        if state.get("status") == "blocked":
            return "generate_report"
        if state.get("dataset_uri"):
            return "inspect_dataset"
        return "plan_task"

    def _after_inspect_dataset(self, state: WorkflowState) -> str:
        if state.get("status") == "blocked":
            return "generate_report"
        return "plan_task"

    def _after_plan(self, state: WorkflowState) -> str:
        if state.get("status") == "blocked":
            return "generate_report"
        if state.get("requires_data"):
            return "run_data_analysis"
        if state.get("requires_literature"):
            return "run_literature_search"
        return "generate_report"

    def _after_data(self, state: WorkflowState) -> str:
        if state.get("requires_literature") and not state.get(
            "literature_search_done"
        ):
            return "run_literature_search"
        if self.review_enabled:
            return "review_results"
        return "generate_report"

    def _after_literature(self, state: WorkflowState) -> str:
        return "review_results" if self.review_enabled else "generate_report"

    def _after_review(self, state: WorkflowState) -> str:
        review = state.get("review_result") or {}
        target = str(review.get("revision_target") or "none")
        if (
            review.get("status") == "needs_revision"
            and target != "none"
            and int(state.get("retry_count", 0)) < self.max_retries
        ):
            return "revise_or_retry"
        return "generate_report"

    def _after_revision(self, state: WorkflowState) -> str:
        review = state.get("review_result") or {}
        target = str(review.get("revision_target") or "none")
        if target in {"data", "both"} and state.get("requires_data"):
            return "run_data_analysis"
        if target in {"literature", "both"} and state.get(
            "requires_literature"
        ):
            return "run_literature_search"
        return "generate_report"

    def _build_graph(self):
        graph = StateGraph(WorkflowState)
        graph.add_node(
            "inspect_request", self._wrap(nodes.inspect_request)
        )
        graph.add_node("inspect_dataset", self._wrap(nodes.inspect_dataset))
        graph.add_node("plan_task", self._wrap(nodes.plan_task))
        graph.add_node(
            "run_data_analysis", self._wrap(nodes.run_data_analysis)
        )
        graph.add_node(
            "run_literature_search",
            self._wrap(nodes.run_literature_search),
        )
        graph.add_node("review_results", self._wrap(nodes.review_results))
        graph.add_node("revise_or_retry", self._wrap(nodes.revise_or_retry))
        graph.add_node("generate_report", self._wrap(nodes.generate_report))

        graph.add_edge(START, "inspect_request")
        graph.add_conditional_edges(
            "inspect_request",
            self._after_inspect_request,
            {
                "inspect_dataset": "inspect_dataset",
                "plan_task": "plan_task",
                "generate_report": "generate_report",
            },
        )
        graph.add_conditional_edges(
            "inspect_dataset",
            self._after_inspect_dataset,
            {
                "plan_task": "plan_task",
                "generate_report": "generate_report",
            },
        )
        graph.add_conditional_edges(
            "plan_task",
            self._after_plan,
            {
                "run_data_analysis": "run_data_analysis",
                "run_literature_search": "run_literature_search",
                "generate_report": "generate_report",
            },
        )
        graph.add_conditional_edges(
            "run_data_analysis",
            self._after_data,
            {
                "run_literature_search": "run_literature_search",
                "review_results": "review_results",
                "generate_report": "generate_report",
            },
        )
        graph.add_conditional_edges(
            "run_literature_search",
            self._after_literature,
            {
                "review_results": "review_results",
                "generate_report": "generate_report",
            },
        )
        graph.add_conditional_edges(
            "review_results",
            self._after_review,
            {
                "revise_or_retry": "revise_or_retry",
                "generate_report": "generate_report",
            },
        )
        graph.add_conditional_edges(
            "revise_or_retry",
            self._after_revision,
            {
                "run_data_analysis": "run_data_analysis",
                "run_literature_search": "run_literature_search",
                "generate_report": "generate_report",
            },
        )
        graph.add_edge("generate_report", END)
        return graph

    def run(
        self,
        user_query: str,
        *,
        dataset_uri: str | Path | None = None,
        task_id: str | None = None,
        task_dir: str | Path | None = None,
    ) -> WorkflowState:
        if not user_query or not user_query.strip():
            raise ValueError("user_query must not be empty")

        task_id = task_id or uuid4().hex[:12]
        if task_dir is None:
            task_dir = self.artifacts_root / task_id
        task_dir = Path(task_dir)
        task_dir.mkdir(parents=True, exist_ok=True)

        dataset_path = Path(dataset_uri) if dataset_uri else None
        initial: WorkflowState = {
            "task_id": task_id,
            "user_query": user_query,
            "dataset_id": dataset_path.stem if dataset_path else None,
            "dataset_uri": str(dataset_path) if dataset_path else None,
            "data_schema": {},
            "workflow_plan": None,
            "analysis_plan": None,
            "analysis_result": None,
            "literature_result": None,
            "review_result": None,
            "messages": [],
            "errors": [],
            "status": "pending",
            "retry_count": 0,
            "task_dir": str(task_dir),
            "report_path": None,
            "requires_data": False,
            "requires_literature": False,
            "data_analysis_done": False,
            "literature_search_done": False,
        }
        result = self.app.invoke(
            initial, config={"recursion_limit": 50}
        )
        try:
            (task_dir / "workflow_state.json").write_text(
                json.dumps(
                    result,
                    ensure_ascii=False,
                    indent=2,
                    default=str,
                ),
                encoding="utf-8",
            )
        except OSError:
            pass
        return result
