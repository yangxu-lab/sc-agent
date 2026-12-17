"""Hybrid keyword + vector retrieval for evidence chunks."""
from __future__ import annotations

from typing import Sequence
from uuid import uuid4

import chromadb
import numpy as np
from chromadb.config import Settings
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ..tools.literature import Evidence
from .embeddings import Embedder, get_embedder
from .vector_store import ChromaVectorStore, VectorStore


class KeywordIndex:
    """TF-IDF cosine lexical index rebuilt from the current evidence set."""

    def __init__(self) -> None:
        self._vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self._matrix = None
        self._items: list[Evidence] = []

    def build(self, evidence: Sequence[Evidence]) -> None:
        self._items = list(evidence)
        if not self._items:
            self._matrix = None
            return
        try:
            self._matrix = self._vectorizer.fit_transform(
                [item.text for item in self._items]
            )
        except ValueError:
            # e.g. empty vocabulary after stop-word removal
            self._matrix = None

    def search(
        self, query: str, top_k: int = 10
    ) -> list[tuple[Evidence, float]]:
        if self._matrix is None or not self._items:
            return []
        try:
            query_vector = self._vectorizer.transform([query])
        except ValueError:
            return []
        scores = cosine_similarity(query_vector, self._matrix)[0]
        order = np.argsort(scores)[::-1][:top_k]
        return [
            (self._items[index], float(scores[index]))
            for index in order
            if scores[index] > 0
        ]


class HybridRetriever:
    """Merge semantic vector hits with TF-IDF keyword hits by normalized score."""

    def __init__(
        self,
        *,
        vector_store: VectorStore | None = None,
        embedder: Embedder | None = None,
        persist_directory=None,
        collection_name: str = "scmas_evidence",
        reset: bool = False,
        vector_weight: float = 0.5,
        keyword_weight: float = 0.5,
        load_existing: bool = False,
    ) -> None:
        if vector_weight < 0 or keyword_weight < 0:
            raise ValueError("retrieval weights must be non-negative")
        if vector_weight + keyword_weight == 0:
            raise ValueError("at least one retrieval weight must be positive")

        if vector_store is None:
            vector_store = ChromaVectorStore(
                persist_directory=persist_directory,
                collection_name=collection_name,
                embedder=embedder,
                reset=reset,
            )
        self.vector_store = vector_store
        self.embedder = (
            embedder
            or getattr(vector_store, "embedder", None)
            or get_embedder()
        )
        self.keyword_index = KeywordIndex()
        self._evidence: dict[str, Evidence] = {}
        self.vector_weight = float(vector_weight)
        self.keyword_weight = float(keyword_weight)

        if load_existing and hasattr(self.vector_store, "all_evidence"):
            for item in self.vector_store.all_evidence():
                self._evidence[item.chunk_id] = item
            self.keyword_index.build(list(self._evidence.values()))

    def index(self, evidence: Sequence[Evidence]) -> None:
        items = list(evidence)
        if not items:
            return
        for item in items:
            self._evidence[item.chunk_id] = item
        self.vector_store.add(items)
        self.keyword_index.build(list(self._evidence.values()))

    def count(self) -> int:
        return len(self._evidence)

    @staticmethod
    def _normalize(scores: dict[str, float]) -> dict[str, float]:
        if not scores:
            return {}
        values = list(scores.values())
        low, high = min(values), max(values)
        if high <= low:
            return {key: 1.0 for key in scores}
        return {
            key: (value - low) / (high - low)
            for key, value in scores.items()
        }

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        candidate_k: int = 20,
    ) -> list[Evidence]:
        query = query.strip()
        if not query:
            raise ValueError("query must not be empty")

        vector_hits = self.vector_store.query(query, n_results=candidate_k)
        keyword_hits = self.keyword_index.search(query, top_k=candidate_k)

        vector_scores = {
            item.chunk_id: score for item, score in vector_hits
        }
        keyword_scores = {
            item.chunk_id: score for item, score in keyword_hits
        }

        evidence_map: dict[str, Evidence] = {
            item.chunk_id: item for item in self._evidence.values()
        }
        for item, _ in vector_hits:
            evidence_map.setdefault(item.chunk_id, item)
        for item, _ in keyword_hits:
            evidence_map.setdefault(item.chunk_id, item)

        candidate_ids = set(vector_scores) | set(keyword_scores)
        vector_normalized = self._normalize(vector_scores)
        keyword_normalized = self._normalize(keyword_scores)

        ranked: list[tuple[Evidence, float]] = []
        for chunk_id in candidate_ids:
            evidence = evidence_map.get(chunk_id)
            if evidence is None:
                continue
            score = (
                self.vector_weight * vector_normalized.get(chunk_id, 0.0)
                + self.keyword_weight * keyword_normalized.get(chunk_id, 0.0)
            )
            ranked.append(
                (
                    evidence.model_copy(
                        update={"retrieval_score": float(score)}
                    ),
                    float(score),
                )
            )

        ranked.sort(key=lambda pair: (-pair[1], pair[0].chunk_id))
        return [evidence for evidence, _ in ranked[:top_k]]


def build_default_retriever() -> HybridRetriever:
    """Create a fresh in-memory hybrid retriever for one literature search.

    A new ephemeral Chroma collection is used per call so evidence from one
    task cannot leak into another task's retrieval.
    """
    embedder = get_embedder()
    client = chromadb.EphemeralClient(
        settings=Settings(anonymized_telemetry=False)
    )
    store = ChromaVectorStore(
        client=client,
        collection_name=f"scmas_evidence_{uuid4().hex}",
        embedder=embedder,
    )
    return HybridRetriever(vector_store=store, embedder=embedder)
