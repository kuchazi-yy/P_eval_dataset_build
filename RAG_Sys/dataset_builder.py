"""从 PaDaS 数据集中抽取 50 条样本并构建 MyData 评测集。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

from data_loader import (
    build_sample_benchmark,
    resolve_dataset_path,
    save_csv,
    save_jsonl,
)


# 根据源数据目录和输出目录生成 50 条评测样本。
def build_50_sample_dataset(
    source_dir: Path,
    output_dir: Path,
    sample_size: int = 50,
    seed: int = 42,
    split_name: str = "test",
) -> Tuple[Path, Path, Path, Path]:
    corpus_path = resolve_dataset_path(source_dir, "corpus.jsonl")
    queries_path = resolve_dataset_path(source_dir, f"queries-{split_name}.jsonl")
    qrels_path = resolve_dataset_path(source_dir, f"qrels-{split_name}.jsonl")

    benchmark_records, corpus_subset_records, manifest = build_sample_benchmark(
        corpus_path=corpus_path,
        queries_path=queries_path,
        qrels_path=qrels_path,
        sample_size=sample_size,
        seed=seed,
        split_name=split_name,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    benchmark_jsonl = output_dir / f"webfaq_{sample_size}_{split_name}.jsonl"
    benchmark_csv = output_dir / f"webfaq_{sample_size}_{split_name}.csv"
    corpus_subset_jsonl = output_dir / f"webfaq_{sample_size}_corpus_subset.jsonl"
    manifest_path = output_dir / f"webfaq_{sample_size}_{split_name}_manifest.json"

    save_jsonl(benchmark_records, benchmark_jsonl)
    save_csv(benchmark_records, benchmark_csv)
    save_jsonl(corpus_subset_records, corpus_subset_jsonl)

    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    return benchmark_jsonl, benchmark_csv, corpus_subset_jsonl, manifest_path
