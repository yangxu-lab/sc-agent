# Phase 7 — Evaluation, Ablation, and Deployment

## Scope

Phase 7 adds:

- a fixed evaluation task set covering normal data analysis, literature,
  combined work, missing data, insufficient condition metadata, invalid tool
  parameters, and review-specific QC omissions;
- deterministic offline evaluation (no LLM): data numerical consistency,
  tool-call success, Review issue detection, clean-case false positives;
- a live single/dual/multi ablation runner with latency and LLM token/call
  tracking;
- a small known-item literature Recall@5 evaluation with verbatim claim support
  checks;
- deterministic extractive evidence statements (`EvidenceClaim`) with
  PMID/chunk citations;
- a retrieval upgrade (retmax=20, ephemeral hybrid/lexical reranking,
  selected-vs-retrieved PMIDs) and a gene-term relevance warning;
- Docker/Compose deployment configuration and architecture/deployment docs.

Evaluation assets live under `evaluation/`. Curated results live under
`evaluation/results/` and are committed; task artifacts and raw datasets remain
gitignored.

## Metrics and how they are measured

| Dimension | Metric | Implementation |
|---|---|---|
| Data correctness | numerical consistency | fixed PBMC 3K plan vs reference values |
| Tool calls | tool-call success rate | executed steps / planned steps |
| Task completion | completed rate / expected status | ablation runner |
| Literature | Recall@5 | known-item PubMed queries |
| Citation reliability | citation integrity + verbatim support + gene relevance | ReviewAgent evidence/claim/relevance checks |
| Review ability | issue detection rate | constructed Review cases |
| Performance | end-to-end latency | ablation runner |
| Cost | LLM calls and tokens | `app/metrics.py` + DeepSeek usage |

## Offline evaluation results

Run: `./.venv/bin/python evaluation/run_offline_eval.py`

| Metric | Result |
|---|---:|
| Numerical consistency | 5/5 (1.000) |
| Tool-call success rate | 10/10 (1.000) |
| Review issue detection | 12/12 (1.000) |
| Clean-case false positives | 0 |

The fixed PBMC 3K plan produced:

- 2,643 cells and 13,697 genes after filtering;
- 2,000 highly variable genes;
- 9 Leiden clusters;
- 225 marker rows (9 × 25).

Review cases cover missing/failed data, missing literature, orphan PMID,
missing evidence for a PMID, malformed evidence chunks, empty literature,
condition comparison without replication metadata, mitochondrial filtering
omission, missing provenance, an unsupported extracted citation, and an extract
that omits the query gene (relevance warning). The clean case produced no
issues.

Result files:
[`offline_eval_latest.md`](../evaluation/results/offline_eval_latest.md),
[`offline_eval_latest.json`](../evaluation/results/offline_eval_latest.json).

## Claim-level citation support and relevance

`app/tools/literature/claims.py` deterministically extracts sentences from
evidence chunks and links each `EvidenceClaim` to a PMID and chunk. The
Literature Agent returns up to `top_k` claims; the report and UI show them as
"Verbatim evidence extracts". The Review Agent checks that:

- the cited PMID exists in the selected PMID list;
- the cited chunk exists in the evidence;
- the claim text is a verbatim substring of that chunk.

Unsupported claims are errors targeting the literature result. A separate
deterministic relevance check warns when a verbatim extract does not explicitly
mention query gene symbols (for example CD3D/CD3E); it is a heuristic, not a
proof of semantic entailment. This is an extractive mechanism, not generative
synthesis: semantic entailment for LLM-written summaries is still future work.
In the latest known-item literature evaluation, **25/25** claims were
verbatim-supported (1.0).

## Retrieval and relevance upgrade

The default workflow now retrieves up to 20 candidates
(`literature_retmax=20`) and reranks evidence chunks with an ephemeral hybrid
retriever (Chroma + TF-IDF) or a deterministic lexical fallback when the
semantic embedder is unavailable. `LiteratureResult` separates:

- `retrieved_pmids`: raw PubMed candidates;
- `pmids`: PMIDs selected for evidence after reranking;
- `evidence`: selected chunks;
- `claims`: verbatim extracts from selected chunks.

The Review Agent adds a `relevance` warning when a verbatim extract does not
explicitly mention query gene symbols (e.g. CD3D/CD3E). The report/UI section
is now labelled "Verbatim evidence extracts" rather than "Key evidence
statements".

Live demos for the CD3D/CD3E query are saved in
[`retrieval_upgrade_latest.json`](../evaluation/results/retrieval_upgrade_latest.json):

| Run | Total hits | Candidates | Selected PMIDs | Review |
|---|---:|---:|---|---|
| `retrieval_upgrade_demo` | 89 | 20 | 33350431, 27016308, 35720370, 19917869, 38962008 | passed, 1 relevance warning |
| `retrieval_upgrade_demo2` | 85 | 20 | 33350431, 30375429, 35720370, 31914842 | passed, 1 relevance warning |

This is an improvement over the earlier 594-hit run whose top 5 were largely
old NK/CD3-complex papers, including a DOR sentence. The selected evidence now
directly mentions CD3D/CD3E and T cells, though one extract per run is still
flagged as not naming the query genes. The exact selected set varies because
LLM query planning and embedding ranking are nondeterministic.

Prompt tuning trade-off: an intermediate aggressive-focus prompt reduced
known-item Recall@5 to 0.6 in one run; the balanced prompt restored it to 0.8.
The upgrade improves the target query's evidence precision but does not
monotonically improve every retrieval metric.

## Live single/dual/multi ablation

Definition of variants:

- **single**: one LLM planning call produces both the data plan and PubMed
  query plan; execution uses the same deterministic tools and report writer;
  there is no separate orchestrator or Review.
- **dual**: the shared workflow router runs Data Analysis and Literature
  agents, but Review is disabled (`review_enabled=False`).
- **multi**: the full workflow with Review.

Tasks used in the main run:

1. `data_qc_cluster` — data-only QC/clustering/marker task on PBMC 3K.
2. `lit_cd3_tcell` — literature-only task on CD3D/CD3E T-cell markers.
3. `condition_without_replication` — disease/control comparison on PBMC 3K
   without condition/donor metadata.

Main result (`evaluation/results/ablation_latest.json`):

| Variant | Runs | Completed rate | Expected-status match | Mean latency (s) | Total tokens | LLM calls |
|---|---:|---:|---:|---:|---:|---:|
| single | 3 | 0.667 | 1.000 | 8.17 | 10,126 | 3 |
| dual | 3 | 0.667 | 1.000 | 9.03 | 6,414 | 5 |
| multi | 3 | 0.667 | 1.000 | 8.59 | 7,253 | 5 |

The condition task was expected to be blocked; all three variants blocked it.
Therefore two of three tasks completed for every variant. The condition
task's actual task type was `blocked` rather than `data_only`; the planning
stage recognized the missing metadata before Review ran.

The main ablation was run before both the extractive-claims and
retrieval-upgrade features; the current default workflow uses retmax=20 with
reranking and relevance checks, so these ablation numbers are a historical
architecture comparison, not current retrieval performance.

### Normal data task

All three variants completed `data_qc_cluster`, with tool success 1.0 and 9
Leiden clusters / 225 markers. The plans were not identical:

| Variant | `max_pct_mt` | cells | genes | clusters | markers |
|---|---:|---:|---:|---:|---:|
| single | null | 2,700 | 13,714 | 9 | 225 |
| dual | null | 2,700 | 13,714 | 9 | 225 |
| multi | 5.0 | 2,643 | 13,697 | 9 | 225 |

These numbers were extracted from the saved workflow states of the run. The
multi-agent plan applied mitochondrial filtering; the single/dual plans did
not. This is concrete evidence that the architecture changes *planning*
behavior, not just the deterministic tool results. When the plan is fixed, the
offline evaluation shows the same tools produce the reference numbers exactly.

### Literature task

All variants completed `lit_cd3_tcell`, retrieved 5 PMIDs and 23 evidence
chunks, and the multi-agent Review passed with no issues. The single-agent
run used one large planning call (3,095 tokens), while dual/multi used two
smaller calls (1,324 / 1,341 tokens). **Fewer LLM calls did not mean lower
token cost** for this task, because the single combined prompt includes the
tool catalog and dataset context.

### Review-specific experiment

To exercise Review, a task was run that explicitly asked for
`max_pct_mt=null`:

`qc_no_mito_filter` — "Run QC, normalization, Leiden clustering, and marker
ranking on the PBMC dataset, but do not filter cells by mitochondrial
percentage; use max_pct_mt=null."

| Variant | Review | Issues | Latency (s) | Tokens | LLM calls |
|---|---|---|---:|---:|---:|
| single | not_run | 0 | 10.83 | 3,702 | 1 |
| dual | not_run | 0 | 9.42 | 4,520 | 2 |
| multi | passed | 1 (`qc` warning) | 11.56 | 5,442 | 2 |

The multi-agent Review detected the missing mitochondrial filter; single and
dual had no Review and reported no issue. Review is deterministic and calls no
LLM, so the multi/dual LLM-call count is the same (2); the token difference is
due to planner output variation, not the Review itself.

Result files:
[`ablation_latest.md`](../evaluation/results/ablation_latest.md),
[`ablation_latest.json`](../evaluation/results/ablation_latest.json),
[`review_ablation/ablation_latest.md`](../evaluation/results/review_ablation/ablation_latest.md).

The ablation runner now also records `filter_max_pct_mt`, cells, genes,
clusters, and marker rows for future runs.

## Literature known-item evaluation

Five topics derived from paper titles were queried with `LiteratureAgent`
(`retmax=5`). The expected paper is the source paper for each topic.

Run: `./.venv/bin/python evaluation/run_literature_eval.py`

- Latest run: Mean Recall@5 **0.800** (4/5).
- Latest failing query: `tcell_ra_scrna` — expected PMID `38962008`,
  retrieved `41680947, 42233398, 42340574, 42900335, 43108658`.
- The failing query moves across runs: earlier runs failed
  `cd3_deficiencies`, and one aggressive-focus prompt run fell to 0.6 (failing
  `cd3_deficiencies` and `anti_cd3_bispecific`). The balanced prompt restored
  0.8. LLM query planning is nondeterministic and prompt-sensitive.
- Claim support: **25/25** extracted statements were verbatim-supported (1.0).
- Per-query latency 6.5–11.1 s; 1,085–1,517 LLM query-planning tokens; one LLM
  call per query.

This is a small known-item set, not a broad relevance evaluation. The failure
is a query-planning/ranking limitation rather than a broken search stack. A
larger labeled set and repeat runs are needed before making general retrieval
claims.

Result files:
[`literature_eval_latest.md`](../evaluation/results/literature_eval_latest.md),
[`literature_eval_latest.json`](../evaluation/results/literature_eval_latest.json).

## What this says about multi-agent architecture

Evidence from this small study:

- **Normal-task completion was not improved by adding agents**: single, dual,
  and multi all completed the normal data and literature tasks.
- **Planning behavior changed**: the multi-agent data plan applied
  mitochondrial filtering while single/dual did not. Architecture affects plan
  quality and QC choices.
- **Review has measurable value on risky cases**: in the targeted experiment,
  only multi caught the missing mitochondrial filter. The offline constructed
  cases show 12/12 detection with 0 clean-case false positives.
- **Review is cheap in LLM calls**: it is deterministic. The multi/dual LLM
  call counts were the same in the targeted experiment.
- **Claim-level citation support is exact for extractive claims**: 25/25
  claims were verbatim-supported. This verifies citation integrity, not the
  semantic quality of a generative summary.
- **Retrieval upgrades improved the target query but were not uniformly
  better**: CD3D/CD3E retrieval went from 594 hits/top-5 old papers to about
  85–89 hits with selected CD3D/CD3E/T-cell evidence; an intermediate prompt
  reduced known-item Recall@5 to 0.6 before the balanced prompt restored 0.8.
- **Fewer LLM calls is not the same as lower cost**: single's combined prompt
  was larger for literature-only work.
- **Latency differences were not decisive** and were measured with one repeat;
  order, warm-up, cache, and network effects are not controlled.

We do **not** claim that multi-agent is inherently better, nor that "using
LangGraph" is evidence of effectiveness. The observed value is in explicit
agent responsibilities, auditable state, deterministic Review checks, and
reproducible artifacts. The cost is additional planning calls and coordination
complexity; single-agent is attractive when cost matters and Review is not
needed.

## Limitations and failure cases

- Small sample: 3 live ablation tasks, 5 known-item literature queries, one
  repeat; no statistical significance.
- Plan variance: LLM planning changed across variants/runs. The ablation uses
  the same data, model, and tools but not the same plan.
- Latency is confounded by ordering, cold/warm caches, and network.
- Token counts are usage counts, not currency cost; no pricing table is
  included.
- The single-agent baseline still uses deterministic Scanpy tools, PubMed
  evidence, and the report writer. It is an orchestration ablation, not a
  claim that one LLM replaces all tools.
- Citation accuracy is exact for the deterministic extractive claims
  (verbatim containment) and the gene-symbol relevance check is heuristic
  (missing-gene detection only). Semantic entailment for LLM-generated
  summaries is not evaluated, and the extractive claims are not generative
  synthesis.
- Known-item retrieval evaluation is small and nondeterministic; the failing
  query changed across runs, and an intermediate prompt reduced Recall@5 to
  0.6 before balancing returned 0.8.
- The 3×3 architecture ablation was run before the retrieval upgrade; its
  literature numbers reflect the earlier retmax=5/no-rerank configuration.
- Evidence comes from PubMed abstracts/metadata, not full text.
- The live condition task blocked at planning, so the Review's
  statistical-design branch was not exercised live; it is covered by the
  constructed offline case.
- Docker configuration was validated as YAML, but this environment has no
  Docker/Podman, so the image was not built here.

## Fresh environment verification

A fresh Python 3.13 venv was created under the project cache and
`requirements-scmas.txt` installed successfully (FastAPI 0.168.1, Streamlit
1.68.0, Scanpy 1.13.1, AnnData 0.14.0, Chroma 1.5.9, LangGraph 1.3.3,
tokenizers 0.21.4, pytest 9.2.0). The full SC-MAS test suite passed:
**96 passed** (the first cold run took about 85 s; later warm runs about 8 s).

In that same clean venv, FastAPI was started and a live literature-only task
completed:

- task id `2b3171c77820`;
- `literature_only`, Review `passed`, no issues;
- 5 PMIDs and 5 verbatim claims;
- report contained `### Key evidence statements` (this label was later renamed
  to `### Verbatim evidence extracts`).

After the retrieval upgrade, the clean-venv suite passed 96 tests, and a new
live demo in the main venv (`retrieval_upgrade_demo2`) completed with 85 hits,
20 candidates, 5 verbatim extracts, Review passed with one relevance warning,
and the report section `### Verbatim evidence extracts`.

This validates the declared requirements and the local non-Docker deployment
path. Docker image build remains unverified in this environment.

## Reproduction

```bash
cd sc-agent

# offline (no LLM): fixed data plan + Review cases
./.venv/bin/python evaluation/run_offline_eval.py

# live known-item literature evaluation
./.venv/bin/python evaluation/run_literature_eval.py

# live ablation on selected tasks
./.venv/bin/python evaluation/run_ablation.py \
  --tasks data_qc_cluster,lit_cd3_tcell,condition_without_replication
```

See [`evaluation/README.md`](../evaluation/README.md) for asset descriptions
and [`DEPLOYMENT.md`](DEPLOYMENT.md) for local/Docker deployment.
