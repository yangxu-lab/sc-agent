# SC-MAS — Single-Cell Multi-Agent Analysis and Literature Evidence Review

[![Tests](https://img.shields.io/badge/tests-96%20passed-brightgreen)](docs/TEST_PLAN.md)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE.txt)

SC-MAS is a research prototype for natural-language single-cell analysis with
PubMed evidence review. It combines LangGraph orchestration, deterministic
Scanpy tools, a multi-candidate PubMed retriever, and a deterministic Review
Agent. Numeric results come from tools; the LLM plans and writes, but does not
calculate results or invent citations.

This public repository is a slim SC-MAS release derived from
[Google PHA](https://github.com/Google-Health/consumer-health-research/tree/main/personal_health_agent)
(Apache-2.0). The original PHA health-agent code is **not** included here; see
[Attribution](#attribution).

## What it does

- **Data-only tasks**: QC, normalization, HVG selection, PCA, neighbors, UMAP,
  Leiden clustering, and Wilcoxon marker ranking on an uploaded `.h5ad`.
- **Literature-only tasks**: PubMed query planning, retrieval, hybrid/lexical
  evidence reranking, and deterministically extracted verbatim quotes with
  PMID/chunk citations.
- **Combined tasks**: data analysis plus literature evidence in one report.
- **Blocked tasks**: missing datasets or condition comparisons without
  donor/sample-level replication metadata are refused instead of overclaimed.
- **Review**: deterministic checks for QC, provenance, citation integrity,
  verbatim support, statistical design, and gene-term relevance.
- **Reports**: Markdown reports with figures, references, dataset SHA256,
  environment versions, limitations, and reproducibility paths.

## Architecture

```text
User
  │
  ▼
Streamlit UI ──HTTP──▶ FastAPI + SQLite task store
                              │
                              ▼
                     LangGraph workflow
                              │
        ┌─────────────────────┼──────────────────────┐
        ▼                     ▼                      ▼
  Data Analysis Agent   Literature Agent       Review Agent
  LLM → validated plan  LLM → PubMed query     QC / provenance
  Scanpy tools          → 20 candidates        citation integrity
                        → rerank → quotes      verbatim support
                                               gene relevance
        └─────────────────────┼──────────────────────┘
                              ▼
                     Report Generator
              Markdown + figures + references + limitations
```

The LangGraph state is intentionally light: paths, plans, summaries, evidence
chunks, and status flags. AnnData objects and count matrices never enter the
graph state.

## Quickstart

Python 3.11+ is recommended; the release was verified on Python 3.13.

```bash
git clone https://github.com/yangxu-lab/sc-agent.git
cd sc-agent

python3 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements-scmas.txt

cp .env.example .env
# Fill SCMAS_DEEPSEEK_API_KEY and NCBI_EMAIL in .env.
# SC-MAS intentionally reads only SCMAS_DEEPSEEK_API_KEY, not a shell-wide
# DEEPSEEK_API_KEY exported for other projects.
```

### Run the test suite

```bash
./scripts/run_scmas_tests.sh
# 96 passed
```

The 96 tests do not require the PBMC dataset. To use an external virtualenv:

```bash
PYTHON_BIN=/path/to/python ./scripts/run_scmas_tests.sh
```

### Optional: download PBMC 3K for data demos

The raw dataset is not committed. Download it into `data/raw/pbmc3k.h5ad`:

```bash
./.venv/bin/python - <<'PY'
import scanpy as sc

adata = sc.datasets.pbmc3k()
adata.write_h5ad("data/raw/pbmc3k.h5ad", compression="gzip")
print(adata.shape)
PY
```

The reference file used for the recorded evaluation is **2,700 cells × 32,738
genes** with SHA256
`439b40f43951eef14a2c3ca604ef7ac951114d4a35a75c7c30dbc9da57c05fb5`.

### Offline evaluation (no LLM)

```bash
./.venv/bin/python evaluation/run_offline_eval.py
```

Latest recorded results:

- numerical consistency: **5/5**;
- Review issue detection: **12/12** on constructed cases;
- clean-case false positives: **0**;
- verbatim claim support: **25/25** on the known-item literature evaluation.

See [`docs/PHASE7_EVALUATION.md`](docs/PHASE7_EVALUATION.md) for the full
protocol and caveats.

### Start API and UI

Terminal 1:

```bash
./.venv/bin/python -m uvicorn app.backend.main:app \
  --host 127.0.0.1 --port 8000
```

Terminal 2:

```bash
SCMAS_API_URL=http://127.0.0.1:8000 \
  ./.venv/bin/python -m streamlit run \
  app/frontend/streamlit_app.py --server.port 8501
```

Open <http://localhost:8501>. Literature-only tasks do not require an uploaded
file; data tasks use `data/raw/pbmc3k.h5ad` or another `.h5ad`.

## Project layout

```text
app/
  agents/          Data Analysis, Literature, Review, Report Generator
  tools/           deterministic Scanpy + PubMed/evidence tools
  workflows/       LangGraph state, nodes, router, retries
  rag/             Chroma/TF-IDF hybrid retrieval and embeddings
  backend/         FastAPI routes and task storage
  frontend/        Streamlit UI
tests/             96 SC-MAS tests
evaluation/        fixed tasks, runners, and latest curated results
scripts/           phase demos and regression script
docs/              architecture, evaluation, test plan, deployment
data/              data policy only; no raw data committed
```

## Data policy

`data/raw/`, `data/processed/`, `data/uploads/`, `data/cache/`, `*.h5ad`,
`data/*.sqlite3*`, and `reports/` are gitignored. Do not force-add them:
uploads may be private, and processed artifacts are reproducible. For sharing
the PBMC dataset, use a GitHub Release asset or a dataset repository rather
than Git history. See [`data/README.md`](data/README.md).

## Evaluation and limitations

This is a research prototype, not a clinical or production system:

- Literature evidence comes from PubMed abstracts/metadata, not full text.
- Claims are deterministic **verbatim extracts**, not generated summaries;
  semantic claim/evidence entailment is not evaluated.
- The known-item retrieval set has only 5 queries and LLM query planning is
  nondeterministic; treat Recall@5 as a diagnostic, not a benchmark result.
- The 3×3 single/dual/multi ablation is a small architecture comparison, not a
  claim that multi-agent systems are universally better.
- The Docker image is configured but not built/verified in this environment.
- Condition-level inference requires donor/sample replication and appropriate
  pseudobulk analysis; cells are not biological replicates.

## Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — components, state, data flow.
- [`docs/PHASE7_EVALUATION.md`](docs/PHASE7_EVALUATION.md) — evaluation
  protocol, results, ablation, and limitations.
- [`docs/TEST_PLAN.md`](docs/TEST_PLAN.md) — full acceptance and evaluation
  test flow.
- [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) — local and Docker deployment.

## Attribution

SC-MAS is derived from Google's **Personal Health Agent (PHA)** reference
implementation, licensed under Apache-2.0:

- Upstream: <https://github.com/Google-Health/consumer-health-research/tree/main/personal_health_agent>
- Original paper: "The anatomy of a personal health agent" (Nature, 2026).
- This repository contains the SC-MAS implementation and does not include the
  legacy PHA health-agent source tree.
- See [`LICENSE.txt`](LICENSE.txt) and [`NOTICE`](NOTICE) for license and
  attribution details.

## License

Apache License 2.0. See [`LICENSE.txt`](LICENSE.txt).
