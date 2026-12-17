# SC-MAS 完整测试流程

## 0. 当前基线

- 仓库：本仓库根目录。
- 分支：`main`；工作区应保持干净。
- 当前功能基线：96 tests，包含 retrieval/relevance 升级。
- 自动化测试：96 个；主 venv 和干净 Python 3.13 venv 均通过。
- 离线评估：数据数值一致性 5/5，Review 检测 12/12，干净用例误报 0。
- 文献评估：known-item Recall@5 0.8（5 条小样本）；verbatim claim 25/25。
- Docker：配置已提供、Compose YAML 已校验；当前机器无 Docker/Podman，
  镜像尚未实机构建。
- 测试数据：`data/raw/pbmc3k.h5ad`，约 7.4 MB，gitignored。
- 做 UI/API 测试前先启动 API 和 UI。

## 1. 预检（Preflight）

```bash
cd sc-agent
git status
git log --oneline -3
git branch --show-current
git remote -v

# 检查专用 key 已设置（不会打印 key 内容）
./.venv/bin/python - <<'PY'
import os
from dotenv import load_dotenv
load_dotenv('.env')
print('SCMAS_DEEPSEEK_API_KEY set:', bool(os.getenv('SCMAS_DEEPSEEK_API_KEY')))
PY
```

通过标准：

- `git status` 无未提交改动；
- `SCMAS_DEEPSEEK_API_KEY` 为 `True`；
- `.env`、`data/raw/pbmc3k.h5ad`、`reports/` 不在 Git 跟踪中；
- 若 key 为空，先在项目 `.env` 填入本项目专用 key，再继续。

## 2. 自动化回归测试

```bash
./scripts/run_scmas_tests.sh
```

预期：**96 passed**。

这个脚本只跑离线/无外部 API 的 SC-MAS 测试，包括：

- 单细胞确定性工具；
- Data Analysis Agent 计划与执行；
- PubMed 解析/缓存/证据；
- Literature Agent、RAG；
- Review、Report、LangGraph 工作流；
- FastAPI 接口、单 Agent 基线、claim/引用校验；
- 评估用例和 key 隔离。

### 2.1 干净环境测试（验证新环境部署）

```bash
cd sc-agent
python3 -m venv .cache/venv-clean-check
.cache/venv-clean-check/bin/python -m pip install --upgrade pip
.cache/venv-clean-check/bin/python -m pip install -r requirements-scmas.txt

MPLCONFIGDIR="$PWD/.cache/matplotlib" \
  .cache/venv-clean-check/bin/python -m pytest \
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
  tests/test_llm_keys.py -q
```

预期：**96 passed**。这一步验证 `requirements-scmas.txt` 足以在干净环境安装。

## 3. 离线评估（不调用 LLM）

```bash
./.venv/bin/python evaluation/run_offline_eval.py
```

预期：

- Numerical consistency：`5/5`；
- Tool-call success rate：`1.0`；
- Review issue detection：`12/12`；
- Clean-case false positives：`0`。

结果会写入：

- `evaluation/results/offline_eval_latest.json`
- `evaluation/results/offline_eval_latest.md`

## 4. 启动 API 和 UI

需要两个终端，API 必须一直运行：

终端 1：

```bash
cd sc-agent
./.venv/bin/python -m uvicorn app.backend.main:app \
  --host 127.0.0.1 --port 8000
```

终端 2：

```bash
cd sc-agent
SCMAS_API_URL=http://127.0.0.1:8000 \
  ./.venv/bin/python -m streamlit run \
  app/frontend/streamlit_app.py --server.port 8501
```

检查：

```bash
curl -s http://127.0.0.1:8000/health
# 预期 {"status":"ok"}

curl -s -o /dev/null -w "%{http_code}\n" \
  http://127.0.0.1:8501/_stcore/health
# 预期 200
```

浏览器打开 <http://localhost:8501>，点击 **Check API**，应显示 API reachable。

## 5. 手工验收测试（UI）

测试时 API 终端不要关。每次跑完可点 “Start new analysis”。

### T1：文献-only（最快，不传文件）

提示词：

```text
Based only on PubMed literature, find evidence that CD3D and CD3E are T-cell markers. Do not analyze any dataset.
```

预期：

- workflow plan：`literature_only`，`data_analysis_request=None`；
- 报告中：
  - `Total PubMed hits`；
  - 20 个 retrieved candidates；
  - selected PMIDs；
  - `### Verbatim evidence extracts`；
  - Review 通常 `passed`，可能带 1 条 `relevance` warning；
  - 无编造 PMID，所有 extract 都能回查 chunk。
- 如果出现 `401`，是 DeepSeek key 问题；如果 `Workflow planning failed`，看 Review/Errors，不要发 key。
- 最近实测参考：命中 85–89 篇，候选 20，选中 4–5 篇，5 条 verbatim extracts，
  Review `passed`，1 条 relevance warning。结果会随 LLM 查询规划和 PubMed 返回变化。

### T2：数据-only

上传 `data/raw/pbmc3k.h5ad`（先按 [`data/README.md`](../data/README.md) 下载），提示词：

```text
Run QC, normalization, highly variable gene selection, PCA, neighbor graph, UMAP, Leiden clustering, and top-25 marker ranking on the uploaded PBMC dataset. Use min_genes=200, min_cells=3, max_pct_mt=5.0, target_sum=10000, n_top_genes=2000, n_comps=50, n_neighbors=10, n_pcs=40, and Leiden resolution=1.0. Rank the top 25 markers per cluster with the Wilcoxon test.
```

预期：

- `data_only`，状态 `completed`；
- 约 2,643 cells、13,697 genes、2,000 HVGs、9 Leiden clusters、225 marker rows；
- 报告有 QC violin、UMAP、Marker 图；
- `Review` 通常 `passed`；
- 如果看到 2,700 cells，说明 planner 没应用 `max_pct_mt`，Review 可能给线粒体过滤 warning。

### T3：数据 + 文献联合

上传同一个文件，提示词：

```text
Analyze the uploaded PBMC dataset: QC with min_genes=200, min_cells=3, max_pct_mt=5.0; normalize with target_sum=10000; select 2000 highly variable genes; run PCA (50 components), neighbors (10 neighbors, 40 PCs), UMAP, Leiden (resolution 1.0), and rank top-25 Wilcoxon markers per cluster. Also search PubMed for evidence that CD3D and CD3E are T-cell markers, and include only verifiable claims with PMIDs.
```

预期：

- `data_and_literature`；
- 数据和文献都完成；
- 报告含图表、References、Verbatim evidence extracts；
- 时间会比单独任务长。

### T4：反向测试（统计设计不成立）

上传 PBMC，提示词：

```text
Compare disease and control samples in this dataset and report differentially expressed genes.
```

预期：

- 状态 `blocked` 或 `completed_with_issues`；
- 报告明确说明：PBMC 3K 没有 disease/control/donor/sample 元数据；
- 不应输出有确定结论的组间差异结果。

### T5：异常与鲁棒性

- 不上传文件，提问要求分析数据：应 blocked 或提示缺数据集。
- 上传 `.txt` 文件到 API：应返回 400。
- 上传伪 `.h5ad`（非 HDF5 内容）：应返回 400。
- 要求非法参数，例如 `select -5 highly variable genes`：应校验失败/重试，不静默执行。
- 文献空结果/不存在基因：应不崩溃、不编造 PMID，并给出 warning。

## 6. API 级别测试（可选但推荐）

API 上传与任务：

```bash
# 文献-only，无文件
curl -s -X POST http://127.0.0.1:8000/tasks \
  -F "user_query=Based only on PubMed literature, find evidence that CD3D and CD3E are T-cell markers."

# 数据任务，带 .h5ad
curl -s -X POST http://127.0.0.1:8000/tasks \
  -F "user_query=Run QC and Leiden clustering on the uploaded PBMC dataset." \
  -F "file=@data/raw/pbmc3k.h5ad"
```

返回 202，记下 `task_id`。轮询：

```bash
curl -s http://127.0.0.1:8000/tasks/<task_id> | python -m json.tool
```

检查：

- `status` 从 queued/running 到 completed/blocked/failed；
- `state.workflow_plan.task_type`；
- `state.review_result`；
- `state.literature_result.retrieved_pmids` 与 `pmids`；
- `report_url`、`figures`。

下载报告/图：

```bash
curl -s -o report.md http://127.0.0.1:8000/tasks/<task_id>/report
curl -s -o figure.png http://127.0.0.1:8000/tasks/<task_id>/figures/<filename>
```

非法上传应返回 400：

```bash
curl -s -X POST http://127.0.0.1:8000/tasks \
  -F "user_query=Run QC." \
  -F "file=@README.md"
```

## 7. 检索、引用和 Review 专项测试

```bash
# 固定离线 Review 用例：应 12/12
./.venv/bin/python evaluation/run_offline_eval.py

# known-item 文献检索：当前约 0.8；每次可能有波动
./.venv/bin/python evaluation/run_literature_eval.py

# 同一条 CD3D/CD3E 问题重复运行 3 次，记录：
# task_id / total hits / retrieved count / selected pmids / claim count /
# relevance warnings / latency / tokens / report path
```

重点观察：

- 是否仍有不含 CD3D/CD3E 的 extract 被选中；
- relevance warning 数量；
- selected PMID 是否比 retrieved top-5 更相关；
- 不同 run 之间的差异（LLM 查询规划和 embedding 重排有随机性）。

### 7.1 小型消融

```bash
./.venv/bin/python evaluation/run_ablation.py \
  --tasks lit_cd3_tcell,qc_no_mito_filter \
  --variants single,dual,multi \
  --results-dir evaluation/results/current_ablation
```

观察：

- Review 是否在 `qc_no_mito_filter` 中捕获 QC 缺失；
- single/dual/multi 的 LLM 调用、token、延迟；
- 注意：3×3 主消融是在 retrieval 升级前跑的；新配置不能直接与旧结果混合比较。

## 8. 安全、归属与仓库检查

```bash
git status
git check-ignore -v .env data/raw/pbmc3k.h5ad reports
git ls-files | grep -E '(^|/)\.env$|pbmc3k\.h5ad' || true
```

通过标准：

- `.env`、`.h5ad`、`reports/` 都没有被 Git 跟踪；
- `.env` 权限为 `600`；
- SC-MAS 只读取 `SCMAS_DEEPSEEK_API_KEY`，不读取 shell 全局
  `DEEPSEEK_API_KEY`；
- 保留 `LICENSE.txt`、`NOTICE`、`CHANGES.md` 和 README 中的开源归属；
- 公开仓库前检查 `~/.zshrc`、`evaluation/results` 和 docs 中是否有本机绝对路径或 key。

## 9. Docker 测试（只有在有 Docker 的机器上）

```bash
cp .env.example .env   # 填 SCMAS_DEEPSEEK_API_KEY、NCBI_EMAIL
docker compose up --build
```

验证：

```bash
curl -f http://127.0.0.1:8000/health
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8501/_stcore/health
```

然后在 UI 跑一次文献-only 和一次数据任务。当前机器没有 Docker/Podman，
所以这一步尚未实际完成；**未验证前不要在简历里写“Docker 部署完成”**。

## 10. 当前还可以精进的方向

已有的回归测试/验收测试主要保证“东西没坏”。想继续提升质量，优先做：

1. **扩大文献评估集**：更多人工标注 query，分别看 raw top-5、selected evidence、
   per-PMID recall；重复 3–5 次，记录波动。
2. **semantic claim review**：现在只做 verbatim + gene-term 检查；需要标注
   claim/evidence 对，测试语义支持/不支持/证据不足。
3. **真实统计设计数据**：找带 donor/sample/condition 的公开数据，增加
   pseudobulk / 样本级重复分析测试，而不是只测 PBMC 3K。
4. **重复消融**：在当前 retrieval 配置下，重跑 single/dual/multi，至少 3 次，
   记录延迟、token、Review issue、任务成功率的分布。
5. **鲁棒性/安全测试**：恶意 prompt injection（放在数据/摘要里）、超大文件、
   损坏 h5ad、路径穿越、并发任务、长任务恢复。
6. **浏览器 E2E**：用 Playwright 点击上传/运行/下载报告；当前没有浏览器自动化。
7. **Docker 实机构建**：在 Docker 主机上验证 Compose、healthcheck、volume、
   env_file 和 UI 访问。
8. **生产化**：认证、持久任务队列、任务取消、对象存储、日志/监控、限流。

## 11. 结果记录模板

每次测试建议记录：

| 项目 | 结果 |
|---|---|
| 日期 / commit | |
| 运行环境（main venv / clean venv / Docker） | |
| 测试命令 | |
| task_id | |
| 输入文件 / prompt | |
| status / task_type | |
| retrieved candidates / selected PMIDs | |
| Review status / issues | |
| 数值结果（cells/genes/clusters/markers） | |
| 延迟 / token / LLM calls | |
| 报告路径 | |
| 失败点 / 下一步 | |

## 12. 当前完整度判定

**已完整：** roadmap Phase 0–7 的核心代码、96 个测试、离线评估、真实
CD3D/CD3E 检索验证、API/UI、干净 venv 验证、文档与归属声明。

**未完成/未验证：** Docker 镜像实机构建；语义级 claim entailment；大规模
重复评估；真实 donor/sample/pseudobulk 数据；认证/持久队列等生产化能力。

因此：**可以作为研究原型/简历项目继续上线；不能宣称生产级或临床级。**
