# Release Notes v1.0

## 当前版本定位

EvalForge v1.0 是面向知识检索任务的半自动化评测集生产线原型。

## 已完成

- 从 PaDaS WebFAQ zho 构建 50 条和 200 条测试子集。
- RAGSys 支持本地规则切片、embedding、`.npy` 向量检索、SQLite 元数据和 LLM rerank。
- benchmark 支持 Hit@3 / MRR@3。
- benchmark 支持 `--answer-mode extractive`，避免 LLM 回答超时中断。
- pipeline 支持 candidate generation、validation、review、release、judge、stale、badcase、agent-report。

## 当前限制

- 已接入 SQLite FTS5 bm25() 关键词召回和 RRF 融合。
- 200 条知识库子集来自 gold 文档，检索难度低于全量真实知识库。
- agent-report 后续可扩展为多实验对比表。

## 下一步

- 增强 BM25/RRF 的可配置参数和实验报告对比。
- 增加 gold docs + 负例文档的更真实知识库版本。
- 将 benchmark badcase 回流到评测集生产线。
