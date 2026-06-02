# 最小 RAG 原型

## 目录职责

- `data_loader.py`：读取 PaDaS 数据和抽样 50 条评测集。
- `chunker.py`：把 corpus 切成 chunk。
- `retriever.py`：BM25 + 向量召回 + RRF 融合。
- `llm_answerer.py`：把检索结果喂给 LLM。
- `dataset_builder.py`：从 PaDaS 抽取 50 条数据到 `MyData`。
- `run_rag.py`：命令行入口。

## 运行方式

### 1. 构建 50 条评测集

```powershell
cd E:\AI_study\ByteDance_EvalForge\RAG_Sys
python .\run_rag.py build-dataset --source-dir ..\PaDaS --output-dir ..\MyData --sample-size 50 --split test
```

### 2. 单条问答

```powershell
python .\run_rag.py ask --corpus ..\PaDaS\corpus.jsonl --question "如何在线使用Gap优惠券？"
```

### 3. 批量评测

```powershell
python .\run_rag.py benchmark --corpus ..\PaDaS\corpus.jsonl --dataset ..\MyData\webfaq_50_test.jsonl
```

## 说明

- 默认使用字符 n-gram 方案，避免中文分词依赖。
- 如果未配置 `OPENAI_API_KEY`，LLM 步骤会退化成基于证据的简化回答。
- `OPENAI_MODEL` 可选，不配置则使用默认值。
