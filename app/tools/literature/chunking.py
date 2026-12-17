"""Text chunking for literature evidence."""
from __future__ import annotations

import re


def chunk_text(
    text: str,
    *,
    chunk_size: int = 500,
    overlap: int = 80,
) -> list[str]:
    """Split text into overlapping chunks.

    Prefers to cut at a sentence boundary when one is available in the second
    half of the window. Whitespace is normalized before chunking.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    if not text or not text.strip():
        return []

    clean = re.sub(r"\s+", " ", text).strip()
    if len(clean) <= chunk_size:
        return [clean]

    chunks: list[str] = []
    start = 0
    while start < len(clean):
        end = min(start + chunk_size, len(clean))
        if end < len(clean):
            window_start = start + chunk_size // 2
            candidates = [
                clean.rfind(boundary, window_start, end)
                for boundary in (". ", "; ", "? ", "! ")
            ]
            boundary_pos = max(candidates)
            if boundary_pos != -1:
                end = boundary_pos + 1
        piece = clean[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(clean):
            break
        # Always make progress even with a large overlap.
        start = max(end - overlap, start + 1)
    return chunks
