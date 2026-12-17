#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.cache/matplotlib}"
PYTHON_BIN="${PYTHON_BIN:-./.venv/bin/python}"

exec "$PYTHON_BIN" -m pytest \
  tests/test_single_cell_tools.py \
  tests/test_data_analysis_agent.py \
  tests/test_pubmed.py \
  tests/test_literature_agent.py \
  tests/test_rag.py \
  tests/test_review_agent.py \
  tests/test_report_generator.py \
  tests/test_workflow.py \
  tests/test_figures.py \
  tests/test_api.py \
  tests/test_single_agent.py \
  tests/test_metrics.py \
  tests/test_evaluation.py \
  tests/test_claims.py \
  tests/test_llm_keys.py \
  -q
