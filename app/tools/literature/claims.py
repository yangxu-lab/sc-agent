"""Deterministic extractive evidence claims and verbatim support checks.

Claims are sentences/fragments copied verbatim from evidence chunks. This keeps
the citation mechanism verifiable without asking an LLM to invent findings.
Generative synthesis with semantic entailment checking remains a future step.
"""
from __future__ import annotations

import re
from typing import Any, Sequence

from .models import Evidence, EvidenceClaim

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

_STOPWORDS = {
    "a", "about", "after", "all", "also", "an", "and", "any", "are", "as",
    "at", "be", "because", "been", "between", "both", "but", "by", "can",
    "could", "did", "do", "does", "for", "from", "had", "has", "have",
    "here", "how", "if", "in", "into", "is", "it", "its", "may", "might",
    "more", "most", "not", "of", "on", "or", "our", "over", "should", "some",
    "such", "than", "that", "the", "their", "these", "they", "this", "those",
    "to", "under", "used", "using", "was", "we", "were", "what", "when",
    "where", "which", "who", "will", "with", "would",
}


def _get(item: Any, key: str, default: Any = None) -> Any:
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)


def _normalize_text(text: Any) -> str:
    return " ".join(str(text or "").lower().split())


def _normalize_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    for token in _TOKEN_RE.findall(str(text).lower()):
        if token in _STOPWORDS or len(token) < 2:
            continue
        if len(token) > 3:
            if token.endswith("ies"):
                token = token[:-3] + "y"
            elif token.endswith("s") and not token.endswith("ss"):
                token = token[:-1]
        tokens.append(token)
    return tokens


def claim_is_supported(
    claim: EvidenceClaim | dict[str, Any],
    evidence: Sequence[Evidence | dict[str, Any]],
) -> bool:
    """Return True only when a claim is a verbatim substring of its chunk."""
    claim_text = _normalize_text(_get(claim, "text", ""))
    if not claim_text:
        return False
    claim_pmid = str(_get(claim, "pmid", "") or "")
    claim_chunk = str(_get(claim, "chunk_id", "") or "")
    for item in evidence:
        if (
            str(_get(item, "pmid", "") or "") == claim_pmid
            and str(_get(item, "chunk_id", "") or "") == claim_chunk
        ):
            chunk_text = _normalize_text(_get(item, "text", ""))
            return bool(chunk_text) and claim_text in chunk_text
    return False


def extract_evidence_claims(
    evidence: Sequence[Evidence | dict[str, Any]],
    topic: str,
    *,
    limit: int = 5,
) -> list[EvidenceClaim]:
    """Select verbatim evidence sentences, preferring topic-overlapping ones.

    One claim per PMID is selected first (when a positive-scoring sentence is
    available), then the remaining slots are filled by score. Every returned
    claim's text is a substring of the cited chunk.
    """
    if limit <= 0:
        return []

    topic_tokens = set(_normalize_tokens(topic))
    candidates: list[dict[str, Any]] = []
    seen: dict[str, int] = {}

    for item in evidence:
        chunk_text = str(_get(item, "text", "") or "")
        chunk_id = str(_get(item, "chunk_id", "") or "")
        pmid = str(_get(item, "pmid", "") or "")
        if not chunk_text or not chunk_id or not pmid:
            continue
        source_type = str(_get(item, "source_type", "abstract") or "abstract")
        title = str(_get(item, "title", "") or "")
        year = _get(item, "year")

        sentences = [
            sentence.strip()
            for sentence in _SENTENCE_RE.split(chunk_text)
            if sentence.strip()
        ]
        if not sentences:
            sentences = [chunk_text.strip()]

        for sentence in sentences:
            if source_type == "metadata":
                if len(sentence) < 3:
                    continue
            elif len(sentence) < 30:
                continue
            sentence_tokens = set(_normalize_tokens(sentence))
            overlap = len(topic_tokens & sentence_tokens)
            score = (
                overlap / len(topic_tokens) if topic_tokens else 0.0
            )
            if sentence.endswith((".", "!", "?")):
                score += 0.05
            key = _normalize_text(sentence)
            candidate = {
                "text": sentence,
                "pmid": pmid,
                "chunk_id": chunk_id,
                "score": score,
                "support_type": "verbatim",
                "source_type": source_type,
                "title": title,
                "year": year,
                "key": key,
            }
            if key in seen:
                if score > candidates[seen[key]]["score"]:
                    candidates[seen[key]] = candidate
                continue
            seen[key] = len(candidates)
            candidates.append(candidate)

    candidates.sort(
        key=lambda item: (item["score"], len(item["text"])),
        reverse=True,
    )

    selected: list[dict[str, Any]] = []
    selected_pmids: set[str] = set()
    selected_texts: set[str] = set()

    for candidate in candidates:
        if len(selected) >= limit:
            break
        if (
            candidate["score"] > 0
            and candidate["pmid"] not in selected_pmids
            and candidate["key"] not in selected_texts
        ):
            selected.append(candidate)
            selected_pmids.add(candidate["pmid"])
            selected_texts.add(candidate["key"])

    for candidate in candidates:
        if len(selected) >= limit:
            break
        if candidate["key"] in selected_texts:
            continue
        selected.append(candidate)
        selected_pmids.add(candidate["pmid"])
        selected_texts.add(candidate["key"])

    return [
        EvidenceClaim(
            text=item["text"],
            pmid=item["pmid"],
            chunk_id=item["chunk_id"],
            score=float(item["score"]),
            source_type=item["source_type"],
            title=item["title"],
            year=item["year"],
        )
        for item in selected
    ]
