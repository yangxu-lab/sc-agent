"""PubMed literature tools for SC-MAS (Phase 3A)."""
from .cache import FileCache
from .chunking import chunk_text
from .claims import (
    claim_is_supported,
    extract_evidence_claims,
)
from .evidence import article_to_evidence
from .models import Evidence, EvidenceClaim, PubMedArticle, SearchResult
from .pubmed import (
    PubMedClient,
    PubMedError,
    parse_pubmed_xml,
)

__all__ = [
    "Evidence",
    "EvidenceClaim",
    "FileCache",
    "PubMedArticle",
    "PubMedClient",
    "PubMedError",
    "SearchResult",
    "article_to_evidence",
    "chunk_text",
    "claim_is_supported",
    "extract_evidence_claims",
    "parse_pubmed_xml",
]
