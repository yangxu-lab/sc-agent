"""Tests for deterministic extractive evidence claims."""
from __future__ import annotations

from app.tools.literature import (
    Evidence,
    EvidenceClaim,
    claim_is_supported,
    extract_evidence_claims,
)


def _evidence(
    pmid: str, text: str, chunk_id: str | None = None
) -> Evidence:
    return Evidence(
        pmid=pmid,
        title="Test paper",
        year=2024,
        source_type="abstract",
        chunk_id=chunk_id or f"{pmid}:abstract:0",
        text=text,
    )


def test_extract_claims_are_verbatim_and_cited() -> None:
    evidence = [
        _evidence(
            "1",
            "CD3D and CD3E are T-cell markers. "
            "Other text about unrelated biology.",
        ),
        _evidence(
            "2",
            "CD3D marks T cells in PBMC samples and is expressed by "
            "lymphocytes. More text.",
        ),
    ]
    claims = extract_evidence_claims(
        evidence, "CD3D CD3E T-cell markers", limit=2
    )
    assert len(claims) == 2
    assert {claim.pmid for claim in claims} == {"1", "2"}
    for claim in claims:
        assert claim_is_supported(claim, evidence)
        source = next(
            item
            for item in evidence
            if item.pmid == claim.pmid
            and item.chunk_id == claim.chunk_id
        )
        assert claim.text in source.text


def test_claim_support_rejects_unsupported_text() -> None:
    evidence = [_evidence("1", "CD3D is expressed by T cells.")]
    supported = EvidenceClaim(
        text="CD3D is expressed by T cells.",
        pmid="1",
        chunk_id="1:abstract:0",
    )
    unsupported = EvidenceClaim(
        text="CD3D marks cardiomyocytes.",
        pmid="1",
        chunk_id="1:abstract:0",
    )
    assert claim_is_supported(supported, evidence)
    assert not claim_is_supported(unsupported, evidence)


def test_extract_claims_handles_empty_evidence() -> None:
    assert extract_evidence_claims([], "CD3D", limit=5) == []
