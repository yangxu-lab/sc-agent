"""Embedding backends for Phase 3B.

Default: Chroma's local ONNX MiniLM-L6-v2 (384 dimensions, no API call).
Fallback: a stateless hashing vectorizer (lexical baseline).
The model cache is redirected into the project workspace because the default
``~/.cache/chroma`` path may be read-only in sandboxed environments.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Protocol, Sequence
import warnings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHROMA_MODEL_DIR = (
    PROJECT_ROOT / ".cache" / "chroma" / "onnx_models" / "all-MiniLM-L6-v2"
)


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        ...

    def embed_query(self, text: str) -> list[float]:
        ...


class HashingEmbedder:
    """Stateless lexical embedding baseline (no model download)."""

    name = "hashing-512"

    def __init__(self, n_features: int = 512) -> None:
        from sklearn.feature_extraction.text import HashingVectorizer

        self.n_features = n_features
        self._vectorizer = HashingVectorizer(
            n_features=n_features,
            alternate_sign=False,
            norm="l2",
            ngram_range=(1, 2),
        )

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        matrix = self._vectorizer.transform(list(texts))
        return matrix.toarray().astype(float).tolist()

    def embed_query(self, text: str) -> list[float]:
        matrix = self._vectorizer.transform([text])
        return matrix.toarray().astype(float)[0].tolist()


class ChromaDefaultEmbedder:
    """Chroma's bundled ONNX MiniLM-L6-v2 semantic embedder."""

    name = "chroma-onnx-minilm-l6-v2"

    def __init__(self) -> None:
        CHROMA_MODEL_DIR.mkdir(parents=True, exist_ok=True)
        from chromadb.utils import embedding_functions

        # Redirect the ONNX download to a workspace-writable directory.
        embedding_functions.ONNXMiniLM_L6_V2.DOWNLOAD_PATH = str(
            CHROMA_MODEL_DIR
        )
        self._function = embedding_functions.DefaultEmbeddingFunction()

    def _encode(self, texts: list[str]) -> list[list[float]]:
        vectors = self._function(texts)
        return [[float(value) for value in vector] for vector in vectors]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._encode(list(texts))

    def embed_query(self, text: str) -> list[float]:
        return self._encode([text])[0]


@lru_cache(maxsize=2)
def _get_embedder(prefer_semantic: bool, warmup: bool) -> Embedder:
    if not prefer_semantic:
        return HashingEmbedder()
    try:
        embedder = ChromaDefaultEmbedder()
        if warmup:
            embedder.embed_query("warmup")
        return embedder
    except Exception as exc:  # noqa: BLE001 - fall back instead of crashing
        warnings.warn(
            f"Semantic embedder unavailable ({exc}); using HashingEmbedder.",
            RuntimeWarning,
            stacklevel=2,
        )
        return HashingEmbedder()


def get_embedder(
    prefer_semantic: bool | None = None,
    *,
    warmup: bool = True,
) -> Embedder:
    """Return a semantic embedder when possible, else a hashing baseline.

    Set ``SCMAS_EMBEDDER=hashing`` to force the lightweight baseline.
    """
    if prefer_semantic is None:
        mode = os.getenv("SCMAS_EMBEDDER", "chroma").strip().lower()
        prefer_semantic = mode not in {
            "hashing",
            "hash",
            "hashing-512",
            "tfidf",
        }
    return _get_embedder(bool(prefer_semantic), warmup)
