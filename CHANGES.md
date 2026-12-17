# Changelog

## 2026-12-17 — Initial public SC-MAS release

- Created a slim public repository from the SC-MAS development fork.
- Removed legacy PHA health-agent code, health sample data, old React/FastAPI
  portals, notebooks, few-shot health notebooks, and legacy PHA tests.
- Kept the SC-MAS implementation under `app/`, 96 SC-MAS tests, evaluation
  runners, selected docs, and the local/Docker deployment configuration.
- Added the deterministic literature pipeline: PubMed candidates,
  hybrid/lexical reranking, selected-evidence PMIDs, verbatim
  `EvidenceClaim` extracts, and gene-term relevance warnings.
- Added a public data policy: raw/processed/uploaded data and reports are not
  committed; PBMC 3K is downloaded locally.
- Added a clean documentation set and fresh single-commit public history.

## Earlier development milestones (kept in the private development history)

- PBMC 3K deterministic single-cell tool layer.
- Data Analysis Agent with LLM planning and Pydantic-validated deterministic
  tools.
- PubMed client, evidence chunks, Chroma/TF-IDF hybrid retrieval, and
  Literature Agent.
- LangGraph orchestration with condition routing, blocked states, and
  bounded revision loops.
- Deterministic Review Agent and evidence-backed Markdown report generator.
- FastAPI + SQLite backend and Streamlit UI.
- Fixed evaluation set, offline numerical/Review checks, single/dual/multi
  ablation, known-item literature evaluation, and Docker configuration.
