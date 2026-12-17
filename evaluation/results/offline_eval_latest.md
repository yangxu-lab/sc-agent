# SC-MAS Phase 7 Offline Evaluation

- Timestamp (UTC): `2026-12-17T11:03:34+00:00`

## Data-analysis numerical consistency

- Status: `success`; planned steps: 10; executed steps: 10
- Tool-call success rate: 1.000
- Numerical consistency: 5/5 (1.000)

| Metric | Expected | Actual | Match |
|---|---:|---:|---|
| `filter_cells_and_genes.n_obs_after` | 2643 | 2643 | True |
| `filter_cells_and_genes.n_vars_after` | 13697 | 13697 | True |
| `select_highly_variable_genes.n_hvg` | 2000 | 2000 | True |
| `run_leiden.n_clusters` | 9 | 9 | True |
| `rank_markers.n_rows` | 225 | 225 | True |

## Review issue detection

- Detection rate: 12/12 (1.000)
- Clean-case false positives: 0 across 1 case(s)

| Case | Expected | Detected | Issues |
|---|---|---|---|
| `missing_data_result` | data (error) | True | data/error |
| `failed_data_result` | data (error) | True | data/error, data/error, provenance/warning |
| `missing_literature_result` | literature (error) | True | literature/error |
| `orphan_pmid` | evidence (error) | True | evidence/error, evidence/warning |
| `missing_evidence_pmid` | evidence (warning) | True | evidence/warning |
| `bad_evidence_chunk` | evidence (error) | True | evidence/error |
| `no_literature_evidence` | evidence (warning) | True | evidence/warning, evidence/warning |
| `condition_without_replication` | statistical_design (error) | True | statistical_design/error |
| `mito_without_filter` | qc (warning) | True | qc/warning |
| `missing_provenance` | provenance (warning) | True | provenance/warning |
| `unsupported_claim` | citation (error) | True | citation/error |
| `relevance_claim` | relevance (warning) | True | relevance/warning |
| `clean_case` | none (clean) | True | (none) |
