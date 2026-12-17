# SC-MAS Deployment and Runbook

## Prerequisites

- Python 3.13 (the project was developed in a local `.venv` with Python
  3.13.5).
- A `.env` file with `SCMAS_DEEPSEEK_API_KEY` (the SC-MAS project key) and
  `NCBI_EMAIL`.
- For PubMed API stability, optionally `NCBI_API_KEY`.
- For Docker: Docker Desktop or Docker Engine with Compose v2.
- The PBMC 3K dataset is only needed for demos/evaluations that analyze it;
  API users can upload their own `.h5ad` file.

## Local run (same machine)

```bash
cd sc-agent

# install (if starting from a fresh checkout)
python3 -m venv .venv
./.venv/bin/pip install -r requirements-scmas.txt

# copy and fill secrets
cp .env.example .env
# edit .env: SCMAS_DEEPSEEK_API_KEY, NCBI_EMAIL, optional NCBI_API_KEY

# terminal 1: API
./.venv/bin/python -m uvicorn app.backend.main:app \
  --host 127.0.0.1 --port 8000

# terminal 2: UI
SCMAS_API_URL=http://127.0.0.1:8000 \
  ./.venv/bin/python -m streamlit run \
  app/frontend/streamlit_app.py --server.port 8501
```

API docs: <http://127.0.0.1:8000/docs>. UI: <http://127.0.0.1:8501>.

## Docker Compose

The repository includes `Dockerfile`, `.dockerignore`, and
`docker-compose.yml`. The Compose file defines an `api` service and a `ui`
service. The API receives secrets from `.env`; the UI talks to
`http://api:8000`.

```bash
cp .env.example .env
# edit .env

docker compose up --build
```

- API: <http://127.0.0.1:8000>
- UI: <http://127.0.0.1:8501>
- API healthcheck: `curl -f http://127.0.0.1:8000/health`
- The API mounts `./data` and `./reports` so uploads, SQLite state, and reports
  survive container restarts.
- The API service starts with `uvicorn app.backend.main:app --host 0.0.0.0
  --port 8000`; the UI service overrides the command with Streamlit.

Docker availability note: this development environment has no `docker` or
`podman` binary, so the Compose YAML was validated with PyYAML but the image
was not built here. Build/run it on a host with Docker before claiming a
verified deployment.

## Fresh environment verification

A fresh Python 3.13 virtualenv was created and dependencies were installed from
`requirements-scmas.txt` (including Scanpy 1.13.1, AnnData 0.14.0, Chroma
1.5.9, LangGraph 1.3.3, FastAPI 0.168.1, Streamlit 1.68.0, tokenizers 0.21.4,
pytest 9.2.0). The SC-MAS test suite passed in that environment:
**96 passed** (cold run about 85 s). FastAPI was also started from that venv
for a live literature-only task, which completed with 5 verbatim claims. The
report label is now `### Verbatim evidence extracts`; after the retrieval
upgrade, the clean-venv suite passed 96 tests and the current workflow
retrieves 20 candidates and reranks them before selecting evidence.

This validates the declared dependency list and the local non-Docker run path.
The Docker image build remains unverified because no container runtime is
available on this machine.

## Environment variables

| Variable | Purpose |
|---|---|
| `SCMAS_DEEPSEEK_API_KEY` | required SC-MAS project-specific DeepSeek key |
| `DEEPSEEK_API_KEY` | legacy PHA / other projects; intentionally ignored by SC-MAS |
| `DEEPSEEK_BASE_URL` | DeepSeek OpenAI-compatible base URL |
| `DEEPSEEK_MODEL` | planning model (default `deepseek-flash`) |
| `DEEPSEEK_MODEL_PRO` | optional stronger model |
| `NCBI_EMAIL` | required contact email for PubMed E-utilities |
| `NCBI_API_KEY` | optional; raises E-utilities rate limit |
| `SCMAS_API_URL` | URL used by the Streamlit frontend |
| `SCMAS_EMBEDDER` | `hashing` to force the offline embedder fallback |
| `MPLCONFIGDIR` | writable matplotlib config/cache directory |

`.env` is gitignored. Do not commit keys, raw data, `.h5ad` files, caches, or
generated reports.

SC-MAS reads only `SCMAS_DEEPSEEK_API_KEY` and deliberately does not fall back
to a shell-wide `DEEPSEEK_API_KEY` (for example exported in `~/.zshrc` for
other projects). This prevents key sharing and makes credential failures
unambiguous. The legacy PHA code can keep using `DEEPSEEK_API_KEY`
independently.

## Runtime directories

| Path | Contents |
|---|---|
| `data/uploads/<task_id>/dataset.h5ad` | uploaded dataset |
| `data/processed/workflows/<task_id>/` | workflow state, plans, result, provenance, processed h5ad |
| `data/scmas.sqlite3` | task status/result store |
| `data/cache/` | PubMed/Chroma caches |
| `reports/<task_id>.md` | Markdown report |
| `reports/figures/<task_id>/` | report figures |

## Evaluation commands

```bash
./.venv/bin/python evaluation/run_offline_eval.py
./.venv/bin/python evaluation/run_literature_eval.py
./.venv/bin/python evaluation/run_ablation.py \
  --tasks data_qc_cluster,lit_cd3_tcell,condition_without_replication
```

See [`PHASE7_EVALUATION.md`](PHASE7_EVALUATION.md) for results and
limitations.

## Production notes

This is a single-user research prototype, not a clinical service. Before using
it beyond local evaluation:

- add authentication/authorization and per-user task isolation;
- replace the in-process background task with a durable queue
  (Celery/RQ/Arq or a managed job service);
- add upload malware scanning, quota enforcement, and cleanup;
- use a managed secrets store and HTTPS;
- add structured logging/metrics with task IDs and node names;
- validate scientific claims and citations with domain experts;
- keep raw data and API keys out of Git and public artifacts.
