"""Turn PubMed records into verifiable evidence chunks."""
from __future__ import annotations

from typing import Literal

from .chunking import chunk_text
from .models import Evidence, PubMedArticle


def article_to_evidence(
    article: PubMedArticle,
    *,
    chunk_size: int = 500,
    overlap: int = 80,
) -> list[Evidence]:
    """Create evidence chunks from an abstract or metadata-only record.

    The source type is never upgraded: an abstract stays ``abstract`` and a
    record without an abstract is marked ``metadata``.
    """
    source_type: Literal["abstract", "metadata"]
    if article.abstract:
        chunks = chunk_text(
            article.abstract, chunk_size=chunk_size, overlap=overlap
        )
        source_type = "abstract"
        label = "abstract"
    elif article.title:
        chunks = [article.title]
        source_type = "metadata"
        label = "metadata"
    else:
        return []

    evidence: list[Evidence] = []
    for index, chunk in enumerate(chunks):
        if not chunk.strip():
            continue
        evidence.append(
            Evidence(
                pmid=article.pmid,
                doi=article.doi,
                title=article.title,
                year=article.year,
                source_type=source_type,
                chunk_id=f"{article.pmid}:{label}:{index}",
                text=chunk,
                retrieval_score=0.0,
            )
        )
    return evidence
