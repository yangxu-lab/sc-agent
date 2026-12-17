# SC-MAS Phase 7 Multi-Agent Ablation

- Timestamp (UTC): `2026-12-16T04:58:43+00:00`
- Tasks: data_qc_cluster, lit_cd3_tcell, condition_without_replication
- Variants: single, dual, multi

## Variant summary

| Variant | Runs | Completed rate | Expected-status match | Mean latency (s) | Total tokens | Total LLM calls |
|---|---:|---:|---:|---:|---:|---:|
| single | 3 | 0.667 | 1.0 | 8.17 | 10126 | 3 |
| dual | 3 | 0.667 | 1.0 | 9.03 | 6414 | 5 |
| multi | 3 | 0.667 | 1.0 | 8.59 | 7253 | 5 |

## Runs

| Task | Variant | Status | Review | Tool rate | PMIDs | Latency (s) | Tokens | LLM calls |
|---|---|---|---|---:|---:|---:|---:|---:|
| `data_qc_cluster` | single | completed | not_run | 1.0 | 0 | 13.83 | 3956 | 1 |
| `data_qc_cluster` | dual | completed | not_run | 1.0 | 0 | 15.80 | 4414 | 2 |
| `data_qc_cluster` | multi | completed | passed | 1.0 | 0 | 12.68 | 5290 | 2 |
| `lit_cd3_tcell` | single | completed | not_run | None | 5 | 7.11 | 3095 | 1 |
| `lit_cd3_tcell` | dual | completed | not_run | None | 5 | 8.54 | 1324 | 2 |
| `lit_cd3_tcell` | multi | completed | passed | None | 5 | 10.33 | 1341 | 2 |
| `condition_without_replication` | single | blocked | not_run | None | 0 | 3.58 | 3075 | 1 |
| `condition_without_replication` | dual | blocked | not_run | None | 0 | 2.76 | 676 | 1 |
| `condition_without_replication` | multi | blocked | None | None | 0 | 2.76 | 622 | 1 |
