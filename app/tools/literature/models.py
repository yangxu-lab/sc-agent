"""Pydantic models for PubMed records and evidence chunks."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PubMedArticle(BaseModel):
    """A normalized PubMed record."""

    model_config = ConfigDict(extra="forbid")

    pmid: str = Field(min_length=1)
    doi: str | None = None
    title: str = ""
    abstract: str = ""
    journal: str | None = None
    year: int | None = None
    authors: list[str] = Field(default_factory=list)
    publication_types: list[str] = Field(default_factory=list)
    source_type: Literal["abstract", "metadata"] = "abstract"


class Evidence(BaseModel):
    """A verifiable evidence chunk tied to a PMID/DOI."""

    model_config = ConfigDict(extra="forbid")

    pmid: str = Field(min_length=1)
    doi: str | None = None
    title: str = ""
    year: int | None = None
    source_type: Literal["abstract", "metadata", "full_text"] = "abstract"
    chunk_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    retrieval_score: float = 0.0


class EvidenceClaim(BaseModel):
    """An extractive, verbatim evidence statement tied to a chunk."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)
    pmid: str = Field(min_length=1)
    chunk_id: str = Field(min_length=1)
    score: float = 0.0
    support_type: Literal["verbatim"] = "verbatim"
    source_type: Literal["abstract", "metadata", "full_text"] = "abstract"
    title: str = ""
    year: int | None = None


class SearchResult(BaseModel):
    """Result of an esearch/efetch round trip."""

    model_config = ConfigDict(extra="forbid")

    term: str
    pmids: list[str] = Field(default_factory=list)
    count: int = 0
    query_translation: str | None = None
    articles: list[PubMedArticle] = Field(default_factory=list)
