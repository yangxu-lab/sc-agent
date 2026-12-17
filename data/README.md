# Data Directory

SC-MAS does not commit raw or processed single-cell data.

| Path | Committed? | Purpose |
|---|---|---|
| `data/raw/` | no | uploaded/downloaded `.h5ad` inputs, including PBMC 3K |
| `data/processed/` | no | generated task artifacts and provenance |
| `data/uploads/` | no | user uploads; may contain private data |
| `data/cache/` | no | PubMed/Chroma caches |
| `data/*.sqlite3*` | no | task state and user requests |

The 96 unit tests do not require the PBMC dataset. For data demos, download it
locally:

```bash
./.venv/bin/python - <<'PY'
import scanpy as sc

adata = sc.datasets.pbmc3k()
adata.write_h5ad("data/raw/pbmc3k.h5ad", compression="gzip")
print(adata.shape)
PY
```

Reference: 2,700 cells × 32,738 genes, SHA256
`439b40f43951eef14a2c3ca604ef7ac951114d4a35a75c7c30dbc9da57c05fb5`.

Do not run `git add -f data`. For sharing the dataset, use a GitHub Release asset
or a dataset repository, and check the original dataset's license/terms before
redistributing it.
