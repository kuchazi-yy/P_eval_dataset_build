"""数据加载与评测集抽样模块。"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


# 逐行读取 JSONL 文件，避免一次性加载大文件。
def iter_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


# 以指定字段为键读取 JSONL 文件，适合查询或文档映射。
def load_jsonl_index(path: Path, key_field: str) -> Dict[int, dict]:
    records: Dict[int, dict] = {}
    for item in iter_jsonl(path):
        records[int(item[key_field])] = item
    return records


# 将 qrels 按 query_id 分组，便于抽样和评测。
def group_qrels_by_query(path: Path) -> Dict[int, List[dict]]:
    grouped: Dict[int, List[dict]] = {}
    for item in iter_jsonl(path):
        query_id = int(item["query-id"])
        grouped.setdefault(query_id, []).append(item)
    return grouped


# 从候选 query_id 中按随机种子抽取固定数量样本。
def sample_query_ids(query_ids: List[int], sample_size: int, seed: int) -> List[int]:
    if sample_size >= len(query_ids):
        return sorted(query_ids)
    rng = random.Random(seed)
    sampled = rng.sample(query_ids, sample_size)
    return sorted(sampled)


# 解析指定基准目录下的真实数据文件路径，兼容平铺或 zho 子目录。
def resolve_dataset_path(base_dir: Path, filename: str) -> Path:
    candidates = [base_dir / filename, base_dir / "zho" / filename]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"找不到数据文件: {filename}")


# 按抽样 query_id 读取对应问题记录，保留原始查询文本。
def load_selected_queries(path: Path, selected_query_ids: set[int]) -> Dict[int, dict]:
    selected: Dict[int, dict] = {}
    for item in iter_jsonl(path):
        query_id = int(item["_id"])
        if query_id in selected_query_ids:
            selected[query_id] = item
    return selected


# 按抽样 corpus_id 读取对应知识文档，供评测集和小型知识库使用。
def load_selected_corpus(path: Path, selected_corpus_ids: set[int]) -> Dict[int, dict]:
    selected: Dict[int, dict] = {}
    for item in iter_jsonl(path):
        corpus_id = int(item["_id"])
        if corpus_id in selected_corpus_ids:
            selected[corpus_id] = item
    return selected


# 截断长文本，便于 CSV 预览和人工检查。
def truncate_text(text: str, max_chars: int = 300) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


# 将记录保存为 JSONL 文件，适合后续管道继续消费。
def save_jsonl(records: List[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


# 将记录保存为 CSV 文件，方便用表格查看抽样结果。
def save_csv(records: List[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        return
    fieldnames = list(records[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


# 生成 50 条抽样评测记录和对应的文档子集，供后续测试系统使用。
def build_sample_benchmark(
    corpus_path: Path,
    queries_path: Path,
    qrels_path: Path,
    sample_size: int = 50,
    seed: int = 42,
    split_name: str = "test",
) -> Tuple[List[dict], List[dict], dict]:
    qrels_by_query = group_qrels_by_query(qrels_path)
    candidate_query_ids = sorted(qrels_by_query.keys())
    selected_query_ids = sample_query_ids(candidate_query_ids, sample_size, seed)

    selected_queries = load_selected_queries(queries_path, set(selected_query_ids))

    selected_corpus_ids: set[int] = set()
    selected_records: List[dict] = []
    sample_id = 1

    for query_id in selected_query_ids:
        query_item = selected_queries.get(query_id)
        if query_item is None:
            continue

        gold_relations = sorted(
            qrels_by_query.get(query_id, []),
            key=lambda x: (-int(x.get("score", 0)), int(x["corpus-id"])),
        )
        gold_doc_ids = [int(item["corpus-id"]) for item in gold_relations]
        if not gold_doc_ids:
            continue

        primary_gold_doc_id = gold_doc_ids[0]
        selected_corpus_ids.update(gold_doc_ids)

        selected_records.append(
            {
                "sample_id": sample_id,
                "query_id": query_id,
                "question": query_item["text"],
                "gold_doc_id": primary_gold_doc_id,
                "gold_doc_ids": gold_doc_ids,
                "source_split": split_name,
            }
        )
        sample_id += 1

    selected_corpus = load_selected_corpus(corpus_path, selected_corpus_ids)

    benchmark_records: List[dict] = []
    for record in selected_records:
        primary_gold_doc_id = int(record["gold_doc_id"])
        gold_doc = selected_corpus.get(primary_gold_doc_id, {})
        gold_doc_text = gold_doc.get("text", "")
        gold_doc_title = gold_doc.get("title", "")

        gold_docs_payload = []
        for corpus_id in record["gold_doc_ids"]:
            doc = selected_corpus.get(int(corpus_id), {})
            gold_docs_payload.append(
                {
                    "doc_id": int(corpus_id),
                    "title": doc.get("title", ""),
                    "text": doc.get("text", ""),
                }
            )

        benchmark_records.append(
            {
                "sample_id": record["sample_id"],
                "query_id": record["query_id"],
                "question": record["question"],
                "gold_doc_id": primary_gold_doc_id,
                "gold_doc_ids": record["gold_doc_ids"],
                "gold_doc_title": gold_doc_title,
                "reference_context": gold_doc_text,
                "gold_documents": gold_docs_payload,
                "source_split": split_name,
                "reference_excerpt": truncate_text(gold_doc_text, 300),
            }
        )

    corpus_subset_records = [
        {
            "_id": doc_id,
            "title": doc.get("title", ""),
            "text": doc.get("text", ""),
        }
        for doc_id, doc in sorted(selected_corpus.items(), key=lambda x: x[0])
    ]

    manifest = {
        "source_dir": str(corpus_path.parent),
        "corpus_path": str(corpus_path),
        "queries_path": str(queries_path),
        "qrels_path": str(qrels_path),
        "sample_size": sample_size,
        "actual_size": len(benchmark_records),
        "seed": seed,
        "split": split_name,
        "query_ids": [item["query_id"] for item in benchmark_records],
        "corpus_doc_count": len(corpus_subset_records),
    }
    return benchmark_records, corpus_subset_records, manifest
