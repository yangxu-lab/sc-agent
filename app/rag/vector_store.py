"""Chroma-backed vector store for evidence chunks."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, Sequence

import chromadb
from chromadb.config import Settings

from ..tools.literature import Evidence
from .embeddings import Embedder, get_embedder

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHROMA_DIR = PROJECT_ROOT / "data" / "cache" / "chroma"


class VectorStore(Protocol):
    def add(self, evidence: Sequence[Evidence]) -> None:
        ...

    def query(
        self, query_text: str, n_results: int = 5
    ) -> list[tuple[Evidence, float]]:
        ...

    def count(self) -> int:
        ...


class ChromaVectorStore:
    """Persistent Chroma collection using caller-supplied embeddings."""

    def __init__(
        self,
        *,
        persist_directory: str | Path | None = None,
        collection_name: str = "scmas_evidence",
        embedder: Embedder | None = None,
        client: Any | None = None,
        reset: bool = False,
    ) -> None:
        self.embedder = embedder or get_embedder()
        if client is None:
            client = chromadb.PersistentClient(
                path=str(persist_directory or DEFAULT_CHROMA_DIR),
                settings=Settings(anonymized_telemetry=False),
            )
        self.client = client
        self.collection_name = collection_name
        if reset:
            try:
                self.client.delete_collection(collection_name)
            except Exception:  # noqa: BLE001 - collection may not exist
                pass
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def _metadata(evidence: Evidence) -> dict[str, Any]:
        return {
            "pmid": evidence.pmid,
            "doi": evidence.doi or "",
            "title": evidence.title,
            "year": evidence.year if evidence.year is not None else 0,
            "source_type": evidence.source_type,
        }

    @staticmethod
    def _evidence_from_result(
        chunk_id: str,
        document: str,
        metadata: dict[str, Any] | None,
        distance: float,
    ) -> Evidence:
        meta = metadata or {}
        year_value = meta.get("year")
        year = int(year_value) if year_value else None
        score = max(0.0, 1.0 - float(distance))
        return Evidence(
            pmid=str(meta.get("pmid", "")),
            doi=meta.get("doi") or None,
            title=str(meta.get("title", "")),
            year=year,
            source_type=meta.get("source_type", "abstract"),
            chunk_id=str(chunk_id),
            text=document,
            retrieval_score=score,
        )

    def add(
        self, evidence: Sequence[Evidence], *, batch_size: int = 128
    ) -> None:
        items = list(evidence)
        if not items:
            return
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            ids = [item.chunk_id for item in batch]
            documents = [item.text for item in batch]
            metadatas = [self._metadata(item) for item in batch]
            embeddings = self.embedder.embed_documents(documents)
            self.collection.upsert(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
                embeddings=embeddings,
            )

    def query(
        self, query_text: str, n_results: int = 5
    ) -> list[tuple[Evidence, float]]:
        count = self.collection.count()
        if count == 0:
            return []
        query_embedding = self.embedder.embed_query(query_text)
        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(int(n_results), count),
            include=["documents", "metadatas", "distances"],
        )
        ids = result.get("ids", [[]])[0]
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]
        hits: list[tuple[Evidence, float]] = []
        for chunk_id, document, metadata, distance in zip(
            ids, documents, metadatas, distances
        ):
            evidence = self._evidence_from_result(
                chunk_id, document, metadata, distance
            )
            hits.append((evidence, evidence.retrieval_score))
        return hits

    def all_evidence(self) -> list[Evidence]:
        result = self.collection.get(include=["documents", "metadatas"])
        ids = result.get("ids", [])
        documents = result.get("documents", [])
        metadatas = result.get("metadatas", [])
        items: list[Evidence] = []
        for chunk_id, document, metadata in zip(ids, documents, metadatas):
            meta = metadata or {}
            year_value = meta.get("year")
            items.append(
                Evidence(
                    pmid=str(meta.get("pmid", "")),
                    doi=meta.get("doi") or None,
                    title=str(meta.get("title", "")),
                    year=int(year_value) if year_value else None,
                    source_type=meta.get("source_type", "abstract"),
                    chunk_id=str(chunk_id),
                    text=document,
                    retrieval_score=0.0,
                )
            )
        return items

    def count(self) -> int:
        return int(self.collection.count())
