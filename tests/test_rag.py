"""Offline tests for the Phase 3B RAG components."""
from __future__ import annotations

import chromadb
from chromadb.config import Settings

from app.rag import (
    ChromaVectorStore,
    HashingEmbedder,
    HybridRetriever,
    KeywordIndex,
    get_embedder,
)
from app.tools.literature import Evidence


def _evidence(pmid: str, text: str) -> Evidence:
    return Evidence(
        pmid=pmid,
        title=f"Title {pmid}",
        year=2025,
        source_type="abstract",
        chunk_id=f"{pmid}:abstract:0",
        text=text,
    )


def test_hashing_embedder() -> None:
    embedder = HashingEmbedder()
    vectors = embedder.embed_documents(
        ["CD3D T cell marker", "B cell receptor"]
    )
    assert len(vectors) == 2
    assert len(vectors[0]) == 512
    query = embedder.embed_query("CD3D T cell")
    assert len(query) == 512
    assert embedder.embed_documents([]) == []


def test_get_embedder_hashing() -> None:
    embedder = get_embedder(prefer_semantic=False)
    assert embedder.name == "hashing-512"


def test_keyword_index_ranks_relevant() -> None:
    items = [
        _evidence(
            "1", "CD3D and CD3E are T-cell markers in single-cell RNA-seq"
        ),
        _evidence("2", "B-cell receptor signaling in lymphoma"),
    ]
    index = KeywordIndex()
    index.build(items)
    hits = index.search("T-cell marker CD3D")
    assert hits
    assert hits[0][0].pmid == "1"


def test_chroma_vector_store_roundtrip() -> None:
    client = chromadb.EphemeralClient(
        settings=Settings(anonymized_telemetry=False)
    )
    store = ChromaVectorStore(
        embedder=HashingEmbedder(),
        client=client,
        collection_name="test_store",
    )
    items = [
        _evidence("1", "CD3D and CD3E are T-cell markers"),
        _evidence("2", "B-cell receptor signaling"),
    ]
    store.add(items)
    assert store.count() == 2

    hits = store.query("T-cell marker CD3D", n_results=2)
    assert hits
    assert hits[0][0].pmid == "1"
    assert 0.0 <= hits[0][1] <= 1.0

    store.add(items)  # upsert, not duplicate
    assert store.count() == 2
    assert {item.pmid for item in store.all_evidence()} == {"1", "2"}


def test_hybrid_retriever() -> None:
    client = chromadb.EphemeralClient(
        settings=Settings(anonymized_telemetry=False)
    )
    embedder = HashingEmbedder()
    store = ChromaVectorStore(
        embedder=embedder,
        client=client,
        collection_name="test_hybrid",
    )
    retriever = HybridRetriever(
        vector_store=store,
        embedder=embedder,
    )
    retriever.index(
        [
            _evidence("1", "CD3D and CD3E are T-cell markers"),
            _evidence("2", "B-cell receptor signaling"),
        ]
    )
    hits = retriever.search("T-cell marker CD3D", top_k=2)
    assert hits
    assert hits[0].pmid == "1"
    assert all(hit.retrieval_score >= 0 for hit in hits)
