"""Offline tests for the PubMed client and evidence conversion."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.tools.literature import (
    PubMedArticle,
    PubMedClient,
    PubMedError,
    article_to_evidence,
    chunk_text,
    parse_pubmed_xml,
)

SAMPLE_XML = """<?xml version="1.0"?>
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>12345678</PMID>
      <Article>
        <Journal>
          <Title>Test Journal</Title>
          <ISOAbbreviation>Test J</ISOAbbreviation>
          <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
        </Journal>
        <ArticleTitle>Test <i>title</i> here</ArticleTitle>
        <Abstract>
          <AbstractText Label="BACKGROUND">Background text.</AbstractText>
          <AbstractText>Conclusion text.</AbstractText>
        </Abstract>
        <AuthorList>
          <Author><LastName>Smith</LastName><ForeName>Jane</ForeName></Author>
          <Author><CollectiveName>Test Group</CollectiveName></Author>
        </AuthorList>
        <PublicationTypeList>
          <PublicationType>Journal Article</PublicationType>
        </PublicationTypeList>
      </Article>
    </MedlineCitation>
    <PubmedData>
      <ArticleIdList>
        <ArticleId IdType="doi">10.1000/test</ArticleId>
      </ArticleIdList>
    </PubmedData>
  </PubmedArticle>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>87654321</PMID>
      <Article>
        <Journal>
          <Title>Metadata Journal</Title>
          <JournalIssue><PubDate><Year>2023</Year></PubDate></JournalIssue>
        </Journal>
        <ArticleTitle>Metadata only title</ArticleTitle>
        <PublicationTypeList>
          <PublicationType>Review</PublicationType>
        </PublicationTypeList>
      </Article>
    </MedlineCitation>
  </PubmedArticle>
</PubmedArticleSet>
"""

ESEARCH_JSON = json.dumps(
    {
        "esearchresult": {
            "count": "2",
            "idlist": ["12345678", "87654321"],
            "querytranslation": "test query",
        }
    }
)


class FakeResponse:
    def __init__(self, text: str, status_code: int = 200, headers=None):
        self.text = text
        self.status_code = status_code
        self.headers = headers or {}


class FakeSession:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0

    def get(self, url, params=None, timeout=None):
        self.calls += 1
        if not self._responses:
            raise AssertionError("No fake response left")
        response = self._responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def test_parse_pubmed_xml() -> None:
    articles = parse_pubmed_xml(SAMPLE_XML)
    assert [article.pmid for article in articles] == ["12345678", "87654321"]

    first = articles[0]
    assert first.doi == "10.1000/test"
    assert first.title == "Test title here"
    assert first.abstract == "BACKGROUND: Background text.\nConclusion text."
    assert first.journal == "Test Journal"
    assert first.year == 2024
    assert first.authors == ["Smith Jane", "Test Group"]
    assert first.publication_types == ["Journal Article"]
    assert first.source_type == "abstract"

    second = articles[1]
    assert second.abstract == ""
    assert second.source_type == "metadata"
    assert second.year == 2023


def test_pubmed_client_search_and_cache(tmp_path: Path) -> None:
    session = FakeSession(
        [FakeResponse(ESEARCH_JSON), FakeResponse(SAMPLE_XML)]
    )
    client = PubMedClient(
        session=session,
        cache_dir=tmp_path / "cache",
        email="test@example.com",
        min_interval=0,
        retry_backoff=0,
    )

    result = client.search("CD3D", retmax=2)
    assert result.count == 2
    assert result.pmids == ["12345678", "87654321"]
    assert result.query_translation == "test query"
    assert [article.pmid for article in result.articles] == [
        "12345678",
        "87654321",
    ]
    assert session.calls == 2

    cached = client.search("CD3D", retmax=2)
    assert cached.pmids == result.pmids
    assert session.calls == 2


def test_pubmed_client_retries_server_error(tmp_path: Path) -> None:
    session = FakeSession(
        [
            FakeResponse("server error", status_code=500),
            FakeResponse(ESEARCH_JSON),
        ]
    )
    client = PubMedClient(
        session=session,
        cache_dir=tmp_path / "cache",
        min_interval=0,
        retry_backoff=0,
        max_retries=3,
    )
    result = client.esearch("test")
    assert result.pmids == ["12345678", "87654321"]
    assert session.calls == 2


def test_pubmed_client_raises_on_http_error(tmp_path: Path) -> None:
    session = FakeSession(
        [FakeResponse("bad request", status_code=400)]
    )
    client = PubMedClient(
        session=session,
        cache_dir=tmp_path / "cache",
        min_interval=0,
        retry_backoff=0,
        max_retries=1,
    )
    with pytest.raises(PubMedError, match="HTTP 400"):
        client.esearch("test")


def test_chunk_text_splits_with_overlap() -> None:
    text = "First sentence. " * 80
    chunks = chunk_text(text, chunk_size=200, overlap=40)
    assert len(chunks) > 1
    assert all(chunks)
    assert all(len(chunk) <= 200 for chunk in chunks)
    assert chunk_text("", chunk_size=100) == []
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=100, overlap=100)


def test_article_to_evidence() -> None:
    article = PubMedArticle(
        pmid="123",
        title="T",
        abstract="A" * 900,
        source_type="abstract",
    )
    evidence = article_to_evidence(article, chunk_size=300, overlap=50)
    assert len(evidence) > 1
    assert all(item.pmid == "123" for item in evidence)
    assert all(item.source_type == "abstract" for item in evidence)
    assert evidence[0].chunk_id == "123:abstract:0"

    metadata_only = article_to_evidence(
        PubMedArticle(
            pmid="456",
            title="Only title",
            abstract="",
            source_type="metadata",
        )
    )
    assert metadata_only[0].source_type == "metadata"
    assert metadata_only[0].text == "Only title"
