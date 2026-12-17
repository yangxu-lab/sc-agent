# SC-MAS Architecture

## Overview

SC-MAS is derived from Google's PHA (Apache-2.0) and adapted to single-cell
transcriptomic analysis and PubMed evidence review. This public slim repository
contains the SC-MAS implementation under `app/`; the legacy PHA health-agent
tree is not included (see the upstream link in the README).

```mermaid
flowchart LR
  U[User] --> UI[Streamlit UI]
  UI -->|HTTP| API[FastAPI backend]
  API --> STORE[(SQLite TaskStore)]
  API --> WF[LangGraph workflow]
  API -->|runs in background| WF
  WF --> ORCH[WorkflowPlanner / router]
  WF --> DA[Data Analysis Agent]
  WF --> LA[Literature Agent]
  WF --> RV[Review Agent]
  WF --> RG[Report Generator]
  DA --> TOOLS[Whitelisted Scanpy tools]
  LA --> PUBMED[PubMed E-utilities]
  LA --> RAG[Hybrid retriever\nChroma + TF-IDF; lexical fallback]
  LA --> CLAIMS[Selected evidence + verbatim extracts]
  RV -->|citation + relevance checks| CLAIMS
  DA --> ART[(processed.h5ad + provenance)]
  RG --> OUT[(Markdown reports + figures)]
  API --> OUT
```

## Layers

| Layer | Location | Responsibility |
|---|---|---|
| SC-MAS tools | `app/tools/` | deterministic single-cell, PubMed, RAG utilities |
| SC-MAS agents | `app/agents/` | planning, analysis, literature, review, report |
| Workflows | `app/workflows/` | LangGraph multi-agent and single-agent variants |
| Web backend | `app/backend/` | FastAPI, SQLite task state, file/report endpoints |
| Web frontend | `app/frontend/` | Streamlit UI using HTTP only |
| Evaluation | `evaluation/` | fixed task set, metrics, results |
| Docs | `docs/` | architecture, evaluation, test plan, deployment |

## Agents and workflow

1. **WorkflowPlanner (orchestrator)** chooses `data_only`, `literature_only`,
   `data_and_literature`, or `blocked` and creates a data request and/or
   literature topic.
2. **Data Analysis Agent** asks the LLM for a whitelisted tool plan, validates
   prerequisites, then executes Scanpy/AnnData tools deterministically.
3. **Literature Agent** asks the LLM for a focused PubMed query plan, retrieves
   up to 20 candidates through E-utilities, reranks evidence chunks with an
   ephemeral hybrid retriever, and deterministically extracts verbatim
   `EvidenceClaim` statements from the selected chunks.
4. **Review Agent** is deterministic. It checks missing/failed components,
   citation integrity, evidence completeness, **claim-level verbatim support**,
   **gene-term relevance warnings**, provenance, mitochondrial QC warnings,
   source-type consistency, and the cells-are-not-replicates constraint.
5. **Report Generator** writes Markdown, embeds QC/UMAP/marker figures, lists
   "Verbatim evidence extracts" with PMID/chunk citations, and records
   references, dataset SHA256, provenance, versions, and limitations.

The LangGraph state is intentionally light: paths, tool summaries, evidence
chunks, and status flags. AnnData objects and count matrices stay inside tool
execution and never enter the graph state.

## Workflow state

`app/workflows/state.py` keeps:

- task id/query/dataset id/URI and dataset schema;
- workflow plan, analysis plan/result, literature result, review result;
- messages and errors (reducer lists);
- status, retry count, task directory, report path;
- `requires_data`, `requires_literature`, and completion flags.

## Storage and artifacts

- `data/uploads/<task_id>/dataset.h5ad`: uploaded dataset.
- `data/processed/workflows/<task_id>/`: plan/result/provenance/processed h5ad.
- `reports/<task_id>.md`: Markdown report.
- `reports/figures/<task_id>/`: generated report figures.
- `data/scmas.sqlite3`: task status/results.
- `data/cache/`: PubMed/Chroma caches.

These paths are gitignored; only code, fixed evaluation assets, docs, and
curated evaluation results are committed.

## Ablation variants

| Variant | Planning | Agents | Review |
|---|---|---|---|
| `single` | one combined LLM plan for data + literature | Data + Literature execution | no |
| `dual` | shared router + separate data/literature planners | Data + Literature | no |
| `multi` | shared router + separate planners | Data + Literature + Review | yes |

The single-agent variant still uses the same deterministic tools and report
writer. It is an orchestration/planning ablation, not a claim that a single LLM
replaces all deterministic components.

## Safety and reproducibility

- No arbitrary Shell/Python code from the LLM; tool names and parameters are
  whitelisted and validated with Pydantic.
- FastAPI upload checks extension, size, and HDF5/AnnData keys.
- Report/figure endpoints validate paths against their roots.
- Secrets come from `.env`/environment variables; `.env` is gitignored.
- PubMed requests have timeouts, rate limiting, retries, and caching.
- Reports record dataset SHA256, software versions, provenance, and tool
  summaries.
- Verbatim evidence extracts are deterministic extracts from evidence chunks;
  the system does not ask the LLM to invent findings.
- Docker support is provided for API and UI; see
  [`DEPLOYMENT.md`](DEPLOYMENT.md).

## Literature retrieval pipeline

1. The LLM plans a focused PubMed query, preserving specific gene symbols and
   distinctive topic phrases.
2. PubMed returns up to `retmax=20` candidates.
3. An ephemeral hybrid retriever (Chroma + TF-IDF) reranks evidence chunks; if
   the semantic embedder is unavailable, a deterministic lexical index is used.
4. `LiteratureResult` keeps raw `retrieved_pmids` and selected `pmids`/evidence
   separately. Only selected evidence is used for verbatim extracts and report
   references.
5. Review adds a warning when a verbatim extract does not mention query gene
   symbols. This is a heuristic; it is not semantic entailment.

## Evaluation

[`PHASE7_EVALUATION.md`](PHASE7_EVALUATION.md) documents the fixed task set,
offline numerical/review checks, literature Recall@5, the retrieval upgrade,
and the single/dual/multi ablation.
