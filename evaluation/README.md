# SC-MAS Evaluation Assets

## Files

| File | Purpose |
|---|---|
| `tasks.json` | fixed live evaluation task set |
| `fixed_data_plan.json` | fixed PBMC 3K data plan used for numerical consistency |
| `expected_data_metrics.json` | reference cells/genes/HVGs/clusters/markers |
| `review_cases.json` | constructed cases for Review issue detection |
| `literature_labels.json` | small known-item PubMed Recall@5 set |
| `run_offline_eval.py` | data consistency + Review detection (no LLM) |
| `run_ablation.py` | live single/dual/multi ablation |
| `run_literature_eval.py` | live known-item literature evaluation |
| `results/` | latest curated experiment records (older timestamped runs removed) |

## Commands

```bash
# no-LLM fixed-plan + Review checks
./.venv/bin/python evaluation/run_offline_eval.py

# live literature known-item evaluation
./.venv/bin/python evaluation/run_literature_eval.py

# live ablation; --tasks / --variants / --repeat / --dry-run are supported
./.venv/bin/python evaluation/run_ablation.py \
  --tasks data_qc_cluster,lit_cd3_tcell,condition_without_replication
```

## Notes

- The PBMC 3K dataset is expected at `data/raw/pbmc3k.h5ad` for data tasks;
  it is gitignored. Use `sc.datasets.pbmc3k()` or an equivalent download.
- The single-agent baseline still uses the deterministic Scanpy tools, PubMed
  evidence pipeline, and report writer. It is an orchestration ablation.
- Latency and token results are preliminary: the sample is small and not
  repeated in a controlled order.
- `literature_labels.json` contains known-item title-derived queries, not a
  broad relevance-labeled retrieval benchmark.
- `run_literature_eval.py` reports raw top-5 retrieval, selected evidence
  PMIDs, and claim support for deterministic verbatim `EvidenceClaim` extracts
  (exact containment). It does not evaluate semantic entailment of
  LLM-generated summaries.
- The default workflow uses `retmax=20` plus reranking; the known-item script
  uses the direct `LiteratureAgent` and keeps raw top-5 Recall@5 separate from
  the selected evidence list.
- `retrieval_upgrade_latest.json` records the live CD3D/CD3E retrieval demos;
  the main 3×3 ablation predates the retrieval upgrade.
- `evaluation/results/` is committed for experiment records; raw task
  artifacts and reports remain gitignored.

See [`../docs/PHASE7_EVALUATION.md`](../docs/PHASE7_EVALUATION.md) for the
analysis and [`../docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md) for the
system diagram.
