"""Offline tests for the Literature Agent."""
from __future__ import annotations

import json

import pytest

from app.agents import (
    LiteratureAgent,
    LiteratureQueryPlan,
    LiteratureResult,
)
from app.agents.errors import PlanGenerationError
from app.tools.literature import PubMedArticle, SearchResult


class StubPubMed:
    def __init__(self, result: SearchResult):
        self.result = result
        self.calls: list[tuple[str, int]] = []

    def search(self, term, *, retmax=10, sort="relevance"):
        self.calls.append((term, retmax))
        return self.result


def _article() -> PubMedArticle:
    return PubMedArticle(
        pmid="123",
        doi="10.1000/test",
        title="Test title",
        abstract=(
            "An abstract about CD3D and CD3E as T-cell markers in PBMC "
            "single-cell RNA-seq."
        ),
        journal="Test Journal",
        year=2025,
        authors=["Smith Jane"],
        source_type="abstract",
    )


def _article_for(pmid: str, abstract: str) -> PubMedArticle:
    return PubMedArticle(
        pmid=pmid,
        title=f"Title {pmid}",
        abstract=abstract,
        year=2025,
        source_type="abstract",
    )


def _plan() -> LiteratureQueryPlan:
    return LiteratureQueryPlan(
        query="CD3D[tiab] AND single-cell[tiab]",
        rationale="connect marker and assay",
        keywords=["CD3D", "single-cell"],
    )


class StubRetriever:
    def __init__(self):
        self.indexed = []
        self.queries = []

    def index(self, evidence):
        self.indexed.extend(evidence)

    def search(self, query, *, top_k=5):
        self.queries.append((query, top_k))
        return self.indexed[:top_k]


def test_plan_query_with_planner() -> None:
    def planner(system: str, user: str) -> str:
        return json.dumps(
            {
                "query": "CD3D[tiab] AND single-cell[tiab]",
                "rationale": "connect marker and assay",
                "keywords": ["CD3D", "single-cell"],
            }
        )

    stub = StubPubMed(SearchResult(term="x"))
    agent = LiteratureAgent(pubmed=stub, planner=planner)
    plan = agent.plan_query("CD3D in single-cell RNA-seq")
    assert plan.query == "CD3D[tiab] AND single-cell[tiab]"
    assert plan.keywords == ["CD3D", "single-cell"]


def test_search_returns_evidence() -> None:
    result = SearchResult(
        term=_plan().query,
        pmids=["123"],
        count=1,
        query_translation="CD3D[tiab]",
        articles=[_article()],
    )
    stub = StubPubMed(result)
    agent = LiteratureAgent(
        pubmed=stub, planner=lambda system, user: "{}"
    )
    out = agent.search("CD3D in PBMC", retmax=2, query_plan=_plan())
    assert stub.calls == [(_plan().query, 2)]
    assert out.pmids == ["123"]
    assert out.retrieved_pmids == ["123"]
    assert out.total_count == 1
    assert out.query == _plan().query
    assert out.rationale == "connect marker and assay"
    assert out.evidence
    assert out.evidence[0].pmid == "123"
    assert out.evidence[0].source_type == "abstract"
    assert out.claims
    assert out.claims[0].pmid == "123"
    assert out.claims[0].chunk_id == "123:abstract:0"
    assert out.claims[0].text in out.evidence[0].text


def test_search_handles_no_results() -> None:
    stub = StubPubMed(SearchResult(term="x", pmids=[], count=0, articles=[]))
    agent = LiteratureAgent(pubmed=stub, planner=lambda system, user: "{}")
    out = agent.search("nothing", query_plan=LiteratureQueryPlan(query="x[tiab]"))
    assert out.pmids == []
    assert out.evidence == []
    assert isinstance(out, LiteratureResult)


def test_search_reranks_and_keeps_retrieved_pmids() -> None:
    result = SearchResult(
        term=_plan().query,
        pmids=["1", "2"],
        count=2,
        articles=[
            _article_for(
                "1",
                "CD3D and CD3E are T-cell markers in human PBMC.",
            ),
            _article_for(
                "2",
                "B-cell receptor signaling in lymphoma.",
            ),
        ],
    )
    stub = StubPubMed(result)
    agent = LiteratureAgent(
        pubmed=stub, planner=lambda system, user: "{}"
    )
    out = agent.search(
        "CD3D T-cell marker",
        retmax=2,
        top_k=1,
        query_plan=_plan(),
    )
    assert out.retrieved_pmids == ["1", "2"]
    assert out.pmids == ["1"]
    assert len(out.evidence) == 1
    assert out.claims


def test_search_uses_retriever() -> None:
    result = SearchResult(
        term=_plan().query,
        pmids=["123"],
        count=1,
        query_translation="CD3D[tiab]",
        articles=[_article()],
    )
    stub = StubPubMed(result)
    retriever = StubRetriever()
    agent = LiteratureAgent(
        pubmed=stub,
        retriever=retriever,
        planner=lambda system, user: "{}",
    )
    out = agent.search(
        "CD3D in PBMC",
        retmax=2,
        query_plan=_plan(),
        top_k=1,
    )
    assert len(out.evidence) == 1
    assert retriever.indexed
    assert retriever.queries == [("CD3D in PBMC", 1)]


def test_plan_query_retries_invalid_json() -> None:
    calls: list[str] = []

    def planner(system: str, user: str) -> str:
        calls.append(user)
        if len(calls) == 1:
            return "not json"
        return json.dumps({"query": "ok[tiab]"})

    stub = StubPubMed(SearchResult(term="x"))
    agent = LiteratureAgent(
        pubmed=stub, planner=planner, max_plan_attempts=2
    )
    plan = agent.plan_query("x")
    assert plan.query == "ok[tiab]"
    assert len(calls) == 2
    assert "previous answer was invalid" in calls[1].lower()


def test_plan_query_raises_after_attempts() -> None:
    stub = StubPubMed(SearchResult(term="x"))
    agent = LiteratureAgent(
        pubmed=stub,
        planner=lambda system, user: "still invalid",
        max_plan_attempts=2,
    )
    with pytest.raises(PlanGenerationError):
        agent.plan_query("x")
