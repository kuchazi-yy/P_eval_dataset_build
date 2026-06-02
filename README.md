# EvalForge

EvalForge 是一个面向 AI Agent 知识检索场景的半自动化评测集生产线。项目覆盖评测集构建、质量验证、人工复核、RAG 检索压测、版本发布、失效检测和 Badcase 回流。

## 快速启动

```bash
python pipeline/runner.py full-build --no-llm --limit 20
```

该命令会顺序执行 500 gold 数据集构建、2000 hard negatives 构建、两套 RAG 索引、gold-only / hard-negative benchmark、数据库复检、CI smoke、cross-judge smoke、MBE、stale、feedback、模型横评 dry-run、审核看板和总览报告。

## 关键报告

| 产物 | 路径 |
| --- | --- |
| full-build 报告 | `reports/full_build_report.json` |
| 统一总览报告 | `reports/evalforge_overview.html` |
| 人工审核看板 | `reports/review_dashboard.html` |
| 模型 2/3 横评 | `reports/model_agent_eval.html` |
| release diff | `reports/release_diff_report.html` |
| Badcase 回流候选 | `data/feedback_candidates.jsonl` |
| 下一轮 seed | `data/feedback_seed_cases.jsonl` |
| stale 替换任务 | `data/replacement_tasks.jsonl` |

## 常用命令

```bash
python pipeline/runner.py ci --no-llm --limit 5
python pipeline/runner.py overview-report
python pipeline/runner.py review-dashboard
python pipeline/runner.py release-diff
python pipeline/runner.py feedback-seed
python pipeline/runner.py replacement-plan
python pipeline/runner.py model-agent-eval --source release --model-indexes 2,3 --limit 5 --no-llm
```

去掉 `--no-llm` 后，`cross-judge` 和 `model-agent-eval` 会读取 `.env` / `.env.example` 中的 LLM 配置并调用外部模型。模型横评默认选择 `LLM_CHECK_MODEL_2` 和 `LLM_CHECK_MODEL_3`。

## 测试

```bash
pip install -r requirements-dev.txt
pytest --alluredir reports/allure-results
```

GitHub Actions 工作流位于 `.github/workflows/evalforge-ci.yml`，用于执行 py_compile、pytest、Allure raw results 生成和 EvalForge CI smoke。
