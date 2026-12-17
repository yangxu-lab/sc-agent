"""Literature Agent for SC-MAS (Phase 3A).

The LLM only plans a PubMed query. All returned records, PMIDs, and evidence
snippets come from real NCBI E-utilities responses.
"""
from __future__ import annotations

import json
import re
import warnings
from typing import TYPE_CHECKING, Any, Callable

from pydantic import BaseModel, ConfigDict, Field

from ..llm import chat_json
from ..tools.literature import (
    Evidence,
    EvidenceClaim,
    PubMedClient,
    article_to_evidence,
    extract_evidence_claims,
)
from .errors import PlanGenerationError

if TYPE_CHECKING:
    from ..rag.retriever import HybridRetriever

Planner = Callable[[str, str], str]

SYSTEM_PROMPT = """You are the query-planning module of SC-MAS's Literature Agent.

Translate a biomedical research topic into one PubMed query.
Use PubMed syntax where helpful, for example:
  (CD3D[tiab] OR CD3E[tiab]) AND (single-cell[tiab] OR scRNA-seq[tiab])

You must not create PMIDs, DOIs, citations, or findings. You only plan the
search query.

Rules:
- Preserve specific gene symbols from the topic (for example CD3D, CD3E).
  Do not replace them with only a generic family term such as "CD3".
- When the topic asks whether genes are cell-type markers, include
  marker, immunophenotyping, flow cytometry, or single-cell RNA-seq terms.
  "expression" alone is too broad.
- Keep the query focused, but preserve distinctive phrases from the topic
  (especially title-like phrases) and core gene/cell-type/assay terms. Do not
  drop them in favor of generic synonyms.
- Design the query to retrieve both supporting and conflicting evidence; do
  not exclude counterexamples or limitations.

Return ONLY a JSON object:
{
  "query": "PubMed query string",
  "rationale": "why this query",
  "keywords": ["key term", "..."]
}
"""


class LiteratureQueryPlan(BaseModel):
    """Structured query plan produced by the LLM."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)
    rationale: str | None = None
    keywords: list[str] = Field(default_factory=list)


class LiteratureResult(BaseModel):
    """Real PubMed records and evidence chunks returned to the caller."""

    model_config = ConfigDict(extra="forbid")

    topic: str
    query: str
    pmids: list[str] = Field(default_factory=list)
    retrieved_pmids: list[str] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    claims: list[EvidenceClaim] = Field(default_factory=list)
    total_count: int = 0
    query_translation: str | None = None
    rationale: str | None = None
    keywords: list[str] = Field(default_factory=list)


def _strip_json_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


class LiteratureAgent:
    """Plan PubMed queries and return verifiable evidence chunks."""

    def __init__(
        self,
        pubmed: PubMedClient | None = None,
        planner: Planner | None = None,
        *,
        model: str | None = None,
        max_plan_attempts: int = 2,
        retriever: "HybridRetriever | None" = None,
        retriever_factory: Callable[[], Any] | None = None,
    ) -> None:
        if max_plan_attempts < 1:
            raise ValueError("max_plan_attempts must be >= 1")
        self.pubmed = pubmed or PubMedClient()
        self._planner = planner
        self.model = model
        self.max_plan_attempts = max_plan_attempts
        self.retriever = retriever
        self.retriever_factory = retriever_factory

    def _call_planner(self, system_prompt: str, user_prompt: str) -> str:
        if self._planner is not None:
            return self._planner(system_prompt, user_prompt)
        return chat_json(system_prompt, user_prompt, model=self.model)

    def plan_query(self, topic: str) -> LiteratureQueryPlan:
        """Ask the LLM for a PubMed query plan, with limited retries."""
        if not topic or not topic.strip():
            raise ValueError("topic must not be empty")

        base_prompt = (
            "Research topic:\n"
            f"{topic.strip()}\n\n"
            "Return the PubMed query plan JSON now."
        )
        last_error: Exception | None = None

        for _ in range(self.max_plan_attempts):
            raw = self._call_planner(SYSTEM_PROMPT, base_prompt)
            try:
                return LiteratureQueryPlan.model_validate_json(
                    _strip_json_fences(raw)
                )
            except Exception as exc:  # noqa: BLE001 - reported back to planner
                last_error = exc
                base_prompt = (
                    f"Research topic:\n{topic.strip()}\n\n"
                    "Your previous answer was invalid.\n"
                    "Previous answer (truncated to 2000 chars):\n"
                    f"{raw[:2000]}\n\n"
                    "Validation error:\n"
                    f"{exc}\n\n"
                    "Return a corrected JSON query plan."
                )

        raise PlanGenerationError(
            "Could not produce a valid literature query plan after "
            f"{self.max_plan_attempts} attempt(s). Last error: {last_error}"
        ) from last_error

    def search(
        self,
        topic: str,
        *,
        retmax: int = 5,
        query_plan: LiteratureQueryPlan | None = None,
        top_k: int = 5,
    ) -> LiteratureResult:
        """Search PubMed and return evidence backed by real records."""
        if not topic or not topic.strip():
            raise ValueError("topic must not be empty")
        plan = query_plan or self.plan_query(topic)
        found = self.pubmed.search(plan.query, retmax=retmax)

        all_evidence: list[Evidence] = []
        for article in found.articles:
            all_evidence.extend(article_to_evidence(article))

        retriever = self.retriever
        if retriever is None and self.retriever_factory is not None:
            try:
                retriever = self.retriever_factory()
            except Exception as exc:  # noqa: BLE001 - fallback to lexical
                warnings.warn(
                    f"Evidence retriever unavailable ({exc}); using lexical "
                    "reranking.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                retriever = None

        selected: list[Evidence] = []
        if retriever is not None and all_evidence:
            try:
                retriever.index(all_evidence)
                selected = retriever.search(topic, top_k=top_k)
            except Exception as exc:  # noqa: BLE001 - fallback to lexical
                warnings.warn(
                    f"Evidence retrieval failed ({exc}); using lexical "
                    "reranking.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                selected = []

        if not selected and all_evidence:
            # Lexical reranking is the deterministic fallback and the default
            # when no semantic retriever is configured.
            from ..rag.retriever import KeywordIndex

            index = KeywordIndex()
            index.build(all_evidence)
            hits = index.search(topic, top_k=top_k)
            if hits:
                selected = [
                    item.model_copy(
                        update={"retrieval_score": float(score)}
                    )
                    for item, score in hits
                ]
            else:
                selected = list(all_evidence[:top_k])

        selected_pmids: list[str] = []
        for item in selected:
            if item.pmid and item.pmid not in selected_pmids:
                selected_pmids.append(item.pmid)

        claims = extract_evidence_claims(
            selected, topic, limit=top_k
        )

        return LiteratureResult(
            topic=topic,
            query=plan.query,
            pmids=selected_pmids,
            retrieved_pmids=list(found.pmids),
            evidence=selected,
            claims=claims,
            total_count=found.count,
            query_translation=found.query_translation,
            rationale=plan.rationale,
            keywords=plan.keywords,
        )
