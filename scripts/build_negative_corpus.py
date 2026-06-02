"""为 WebFAQ 200 条 RAG 数据集构造 gold docs + negative docs 混合语料。

默认输入：
- gold 文档：MyData/webfaq_200_corpus_subset.jsonl
- 评测集：MyData/webfaq_200_test.jsonl
- 全量候选语料：PaDaS/corpus.jsonl

默认输出：
- MyData/webfaq_200_corpus_with_negatives.jsonl
- MyData/webfaq_200_corpus_with_negatives_manifest.json
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Iterable


# 逐行读取 JSONL 文件，避免一次性把大语料全部加载到内存。
def iter_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


# 写出 JSONL 文件，保持中文不转义，便于直接查看。
def save_jsonl(records: Iterable[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


# 统一 doc_id 类型，兼容字符串和整数形式的 _id。
def normalize_doc_id(value: object) -> int:
    return int(value)


# 从当前 200 条 gold corpus 中读取正例文档，并去重。
def load_gold_docs(gold_corpus_path: Path) -> list[dict]:
    docs = []
    seen = set()
    for item in iter_jsonl(gold_corpus_path):
        doc_id = normalize_doc_id(item["_id"])
        if doc_id in seen:
            continue
        seen.add(doc_id)
        docs.append({"_id": doc_id, "title": item.get("title", ""), "text": item.get("text", "")})
    return docs


# 从评测集中读取所有 gold_doc_ids，避免负例误采到标准答案文档。
def load_gold_doc_ids(dataset_path: Path) -> set[int]:
    gold_ids: set[int] = set()
    for item in iter_jsonl(dataset_path):
        for doc_id in item.get("gold_doc_ids", []):
            gold_ids.add(normalize_doc_id(doc_id))
        if "gold_doc_id" in item:
            gold_ids.add(normalize_doc_id(item["gold_doc_id"]))
    return gold_ids


# 为 hard negative 构造轻量字符 n-gram 特征，适合中文短文本粗召回。
def char_ngrams(text: str, n: int = 3, limit: int = 200) -> set[str]:
    compact = re.sub(r"\s+", "", text)
    compact = re.sub(r"[^\w\u4e00-\u9fff]", "", compact)
    if len(compact) < n:
        return {compact} if compact else set()
    grams = {compact[idx : idx + n] for idx in range(0, len(compact) - n + 1)}
    if len(grams) <= limit:
        return grams
    return set(list(grams)[:limit])


# 计算两个 n-gram 集合的 Jaccard 相似度。
def jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / max(len(left | right), 1)


# 读取评测问题的字符 n-gram 特征，供 hard negative 打分使用。
def load_query_features(dataset_path: Path) -> list[set[str]]:
    features = []
    for item in iter_jsonl(dataset_path):
        features.append(char_ngrams(str(item.get("question", ""))))
    return features


# 从全量 corpus 中使用 reservoir sampling 随机抽取负例文档。
def sample_random_negatives(
    full_corpus_path: Path,
    excluded_doc_ids: set[int],
    negative_count: int,
    seed: int,
) -> list[dict]:
    rng = random.Random(seed)
    reservoir: list[dict] = []
    seen = 0
    for item in iter_jsonl(full_corpus_path):
        doc_id = normalize_doc_id(item["_id"])
        if doc_id in excluded_doc_ids:
            continue
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        seen += 1
        record = {"_id": doc_id, "title": item.get("title", ""), "text": text}
        if len(reservoir) < negative_count:
            reservoir.append(record)
        else:
            idx = rng.randint(0, seen - 1)
            if idx < negative_count:
                reservoir[idx] = record
    return reservoir


# 从全量 corpus 中抽取 hard negative：和问题文本相似，但不属于 gold 文档集合。
def sample_hard_negatives(
    full_corpus_path: Path,
    dataset_path: Path,
    excluded_doc_ids: set[int],
    negative_count: int,
    candidate_pool_size: int,
    seed: int,
) -> list[dict]:
    rng = random.Random(seed)
    query_features = load_query_features(dataset_path)
    scored: list[tuple[float, float, dict]] = []
    scanned = 0

    for item in iter_jsonl(full_corpus_path):
        doc_id = normalize_doc_id(item["_id"])
        if doc_id in excluded_doc_ids:
            continue
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        scanned += 1
        if scanned > candidate_pool_size:
            break

        doc_features = char_ngrams(text)
        score = max((jaccard(q, doc_features) for q in query_features), default=0.0)
        if score <= 0:
            continue

        record = {"_id": doc_id, "title": item.get("title", ""), "text": text}
        scored.append((score, rng.random(), record))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return [record for _, _, record in scored[:negative_count]]


# 合并 gold 文档和负例文档，并补充 source_label 方便后续分析。
def merge_with_labels(gold_docs: list[dict], negative_docs: list[dict]) -> list[dict]:
    merged = []
    for item in gold_docs:
        record = dict(item)
        record["source_label"] = "gold"
        merged.append(record)
    for item in negative_docs:
        record = dict(item)
        record["source_label"] = "negative"
        merged.append(record)
    return merged


# 保存构造参数和输出统计，用于复现实验。
def save_manifest(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


# 解析命令行参数。
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="构建 WebFAQ gold docs + negative docs 混合 RAG corpus")
    parser.add_argument("--full-corpus", type=Path, default=Path("PaDaS/corpus.jsonl"))
    parser.add_argument("--gold-corpus", type=Path, default=Path("MyData/webfaq_200_corpus_subset.jsonl"))
    parser.add_argument("--dataset", type=Path, default=Path("MyData/webfaq_200_test.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("MyData/webfaq_200_corpus_with_negatives.jsonl"))
    parser.add_argument("--manifest", type=Path, default=Path("MyData/webfaq_200_corpus_with_negatives_manifest.json"))
    parser.add_argument("--negative-count", type=int, default=800)
    parser.add_argument("--mode", choices=["random", "hard"], default="random")
    parser.add_argument("--candidate-pool-size", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


# 主入口：读取 gold 文档，抽取负例，写出混合 corpus 和 manifest。
def main() -> None:
    args = parse_args()
    gold_docs = load_gold_docs(args.gold_corpus)
    gold_doc_ids = load_gold_doc_ids(args.dataset) | {normalize_doc_id(item["_id"]) for item in gold_docs}
    hard_negative_count = 0
    random_fill_count = 0

    if args.mode == "random":
        negative_docs = sample_random_negatives(
            full_corpus_path=args.full_corpus,
            excluded_doc_ids=gold_doc_ids,
            negative_count=args.negative_count,
            seed=args.seed,
        )
        for item in negative_docs:
            item["negative_type"] = "random"
    else:
        hard_negative_docs = sample_hard_negatives(
            full_corpus_path=args.full_corpus,
            dataset_path=args.dataset,
            excluded_doc_ids=gold_doc_ids,
            negative_count=args.negative_count,
            candidate_pool_size=args.candidate_pool_size,
            seed=args.seed,
        )
        for item in hard_negative_docs:
            item["negative_type"] = "hard"
        hard_negative_count = len(hard_negative_docs)

        selected_negative_ids = {normalize_doc_id(item["_id"]) for item in hard_negative_docs}
        remaining_count = max(args.negative_count - len(hard_negative_docs), 0)
        random_fill_docs: list[dict] = []
        if remaining_count:
            random_fill_docs = sample_random_negatives(
                full_corpus_path=args.full_corpus,
                excluded_doc_ids=gold_doc_ids | selected_negative_ids,
                negative_count=remaining_count,
                seed=args.seed + 1,
            )
            for item in random_fill_docs:
                item["negative_type"] = "random_fill"
        random_fill_count = len(random_fill_docs)
        negative_docs = hard_negative_docs + random_fill_docs

    merged = merge_with_labels(gold_docs, negative_docs)
    save_jsonl(merged, args.output)
    save_manifest(
        args.manifest,
        {
            "full_corpus": str(args.full_corpus),
            "gold_corpus": str(args.gold_corpus),
            "dataset": str(args.dataset),
            "output": str(args.output),
            "mode": args.mode,
            "seed": args.seed,
            "gold_docs": len(gold_docs),
            "negative_docs": len(negative_docs),
            "hard_negative_docs": hard_negative_count,
            "random_fill_docs": random_fill_count,
            "total_docs": len(merged),
            "negative_count_requested": args.negative_count,
            "candidate_pool_size": args.candidate_pool_size,
        },
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "manifest": str(args.manifest),
                "gold_docs": len(gold_docs),
                "negative_docs": len(negative_docs),
                "total_docs": len(merged),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
