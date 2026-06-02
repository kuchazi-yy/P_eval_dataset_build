"""RAG 原型入口脚本：本地/LLM 切片、embedding 召回、npy/SQLite 索引、LLM rerank、LLM 回答。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

from chunker import build_chunk_records
from data_loader import iter_jsonl
from dataset_builder import build_50_sample_dataset
from llm_answerer import answer_question, answer_question_safe


# 读取 JSONL 文件为记录列表，适合小型运行时调用。
def load_jsonl_records(path: Path) -> List[dict]:
    return list(iter_jsonl(path))


# 读取全文 corpus 并构建 chunk 集合。
def build_chunks_from_corpus(corpus_path: Path, chunk_size: int, overlap: int, cache_dir: Path | str = ".cache/chunks", chunk_mode: str = "local") -> List[dict]:
    corpus_records = load_jsonl_records(corpus_path)
    return build_chunk_records(corpus_records, chunk_size=chunk_size, overlap=overlap, cache_dir=cache_dir, chunk_mode=chunk_mode)


# 将查询结果输出为可读文本，便于命令行检查。
def print_retrieval_results(question: str, hits: List[dict], answer: str) -> None:
    print("=" * 80)
    print(f"问题: {question}")
    print("-" * 80)
    for idx, hit in enumerate(hits, start=1):
        score = float(hit.get("rerank_score", hit.get("embedding_score", hit.get("fused_score", 0.0))))
        print(f"[Top {idx}] doc_id={hit['doc_id']} chunk_id={hit['chunk_id']} score={score:.6f}")
        if hit.get("rerank_reason"):
            print(f"重排理由: {hit['rerank_reason']}")
        print(hit["chunk_text"][:500])
        print("-" * 80)
    print("LLM回答:")
    print(answer)
    print("=" * 80)


def build_retriever(
    corpus_path: Path,
    chunk_size: int,
    overlap: int,
    chunk_cache_dir: Path | str,
    embedding_cache_dir: Path | str,
    chunk_mode: str = "local",
    index_path: Path | None = None,
    db_path: Path | None = None,
    force_rebuild: bool = False,
):
    """构建或加载检索器。

    index_path 指向 FAISS 索引文件；同名 .npy 保存向量备份；db_path 指向 SQLite 元数据库。
    """
    from retriever import HybridRetriever

    if index_path:
        resolved_db_path = db_path or index_path.with_suffix(".sqlite")
        vectors_path = index_path.with_suffix(".npy")
        if vectors_path.exists() and resolved_db_path.exists() and not force_rebuild:
            return HybridRetriever.load_index(index_path, db_path=resolved_db_path)

    chunks = build_chunks_from_corpus(corpus_path, chunk_size=chunk_size, overlap=overlap, cache_dir=chunk_cache_dir, chunk_mode=chunk_mode)
    retriever = HybridRetriever(chunks, cache_dir=embedding_cache_dir).fit(force_rebuild=force_rebuild)
    if index_path:
        retriever.save_index(index_path, db_path=db_path)
    return retriever


# 离线构建切片、embedding、npy 索引和 SQLite 元数据。
def build_index(
    corpus_path: Path,
    index_path: Path,
    db_path: Path | None,
    chunk_size: int,
    overlap: int,
    chunk_mode: str,
    chunk_cache_dir: Path,
    embedding_cache_dir: Path,
    force_rebuild: bool,
) -> None:
    retriever = build_retriever(
        corpus_path=corpus_path,
        chunk_size=chunk_size,
        overlap=overlap,
        chunk_cache_dir=chunk_cache_dir,
        embedding_cache_dir=embedding_cache_dir,
        chunk_mode=chunk_mode,
        index_path=index_path,
        db_path=db_path,
        force_rebuild=force_rebuild,
    )
    backend = retriever.vector_store.backend if retriever.vector_store else "memory"
    sqlite_path = db_path or index_path.with_suffix(".sqlite")
    print(f"chunk 数: {retriever.metadata_store.count_chunks() if retriever.metadata_store else len(retriever.chunk_records)}")
    print(f"切片模式: {chunk_mode}")
    print(f"向量后端: {backend}")
    print(f"索引参数路径: {index_path}")
    print(f"向量备份路径: {index_path.with_suffix('.npy')}")
    print(f"SQLite元数据路径: {sqlite_path}")


# 运行单条问答流程：embedding 召回、LLM rerank、LLM 回答。
def run_single_question(
    corpus_path: Path,
    question: str,
    chunk_size: int,
    overlap: int,
    top_k: int,
    candidate_k: int,
    rrf_k: int,
    chunk_mode: str,
    answer_mode: str,
    index_path: Path | None,
    db_path: Path | None,
) -> None:
    retriever = build_retriever(corpus_path, chunk_size, overlap, ".cache/chunks", ".cache/embeddings", chunk_mode, index_path, db_path=db_path)
    hits = retriever.retrieve(question, candidate_k=candidate_k, top_k=top_k, rrf_k=rrf_k)
    answer, _ = answer_question_safe(question, hits, answer_mode=answer_mode)
    print_retrieval_results(question, hits, answer)


# 计算 benchmark 的检索命中率和 MRR。
def evaluate_benchmark(
    corpus_path: Path,
    benchmark_path: Path,
    chunk_size: int,
    overlap: int,
    top_k: int,
    candidate_k: int,
    rrf_k: int,
    chunk_mode: str,
    answer_mode: str,
    index_path: Path | None,
    db_path: Path | None,
    output_path: Path | None,
) -> None:
    retriever = build_retriever(corpus_path, chunk_size, overlap, ".cache/chunks", ".cache/embeddings", chunk_mode, index_path, db_path=db_path)
    benchmark_records = load_jsonl_records(benchmark_path)

    total = 0
    hit_at_k = 0
    mrr_sum = 0.0
    results: List[dict] = []

    for item in benchmark_records:
        question = item["question"]
        gold_doc_ids = {int(doc_id) for doc_id in item.get("gold_doc_ids", [])}
        hits = retriever.retrieve(question, candidate_k=candidate_k, top_k=top_k, rrf_k=rrf_k)
        retrieved_doc_ids = [int(hit["doc_id"]) for hit in hits]

        rank = 0
        for idx, doc_id in enumerate(retrieved_doc_ids, start=1):
            if doc_id in gold_doc_ids:
                rank = idx
                break

        total += 1
        if rank > 0:
            hit_at_k += 1
            mrr_sum += 1.0 / rank
        llm_answer, resolved_answer_mode = answer_question_safe(question, hits, answer_mode=answer_mode)

        results.append(
            {
                "sample_id": item["sample_id"],
                "query_id": item["query_id"],
                "question": question,
                "gold_doc_ids": list(gold_doc_ids),
                "retrieved_doc_ids": retrieved_doc_ids,
                "retrieved_chunks": [
                    {
                        "doc_id": hit.get("doc_id"),
                        "chunk_id": hit.get("chunk_id"),
                        "embedding_rank": hit.get("embedding_rank"),
                        "bm25_rank": hit.get("bm25_rank"),
                        "rrf_score": hit.get("rrf_score"),
                        "recall_sources": hit.get("recall_sources", []),
                        "rerank_rank": hit.get("rerank_rank"),
                    }
                    for hit in hits
                ],
                "hit": rank > 0,
                "mrr_contribution": 1.0 / rank if rank > 0 else 0.0,
                "retriever": "llm-rag",
                "chunk_mode": chunk_mode,
                "chunk_size": chunk_size,
                "overlap": overlap,
                "index_path": str(index_path) if index_path else "",
                "db_path": str(db_path) if db_path else "",
                "candidate_k": candidate_k,
                "top_k": top_k,
                "rrf_k": rrf_k,
                "answer_mode": resolved_answer_mode,
                "llm_answer": llm_answer,
            }
        )

    hit_rate = hit_at_k / max(total, 1)
    mrr = mrr_sum / max(total, 1)
    print(f"样本数: {total}")
    print(f"Hit@{top_k}: {hit_rate:.4f}")
    print(f"MRR@{top_k}: {mrr:.4f}")

    output_path = output_path or benchmark_path.parent / f"{benchmark_path.stem}_results.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"结果已保存: {output_path}")


# 构建抽样评测集文件。
def build_dataset(source_dir: Path, output_dir: Path, sample_size: int, seed: int, split_name: str) -> None:
    benchmark_jsonl, benchmark_csv, corpus_subset_jsonl, manifest_path = build_50_sample_dataset(
        source_dir=source_dir,
        output_dir=output_dir,
        sample_size=sample_size,
        seed=seed,
        split_name=split_name,
    )
    print(f"评测集已生成: {benchmark_jsonl}")
    print(f"表格预览已生成: {benchmark_csv}")
    print(f"知识子集已生成: {corpus_subset_jsonl}")
    print(f"清单已生成: {manifest_path}")


# 解析命令行参数。
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LLM RAG 原型")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser("build-dataset", help="从 PaDaS 抽取样本")
    build_parser.add_argument("--source-dir", type=Path, default=Path(r"..\PaDaS"))
    build_parser.add_argument("--output-dir", type=Path, default=Path(r"..\MyData"))
    build_parser.add_argument("--sample-size", type=int, default=50)
    build_parser.add_argument("--seed", type=int, default=42)
    build_parser.add_argument("--split", type=str, default="test", choices=["train", "test"])

    index_parser = subparsers.add_parser("build-index", help="离线构建 chunk、npy 向量索引与 SQLite 元数据")
    index_parser.add_argument("--corpus", type=Path, default=Path(r"..\PaDaS\corpus.jsonl"))
    index_parser.add_argument("--index", type=Path, default=Path(r"..\MyData\rag_index.faiss"))
    index_parser.add_argument("--db", type=Path, default=Path(r"..\MyData\rag_metadata.sqlite"))
    index_parser.add_argument("--chunk-size", type=int, default=1600)
    index_parser.add_argument("--overlap", type=int, default=120)
    index_parser.add_argument("--chunk-mode", choices=["local", "llm"], default="local", help="local=本地规则切片；llm=LLM语义切片")
    index_parser.add_argument("--chunk-cache-dir", type=Path, default=Path(".cache/chunks"))
    index_parser.add_argument("--embedding-cache-dir", type=Path, default=Path(".cache/embeddings"))
    index_parser.add_argument("--force-rebuild", action="store_true")

    ask_parser = subparsers.add_parser("ask", help="对单条问题运行 RAG")
    ask_parser.add_argument("--corpus", type=Path, default=Path(r"..\PaDaS\corpus.jsonl"))
    ask_parser.add_argument("--index", type=Path, default=Path(r"..\MyData\rag_index.faiss"))
    ask_parser.add_argument("--db", type=Path, default=Path(r"..\MyData\rag_metadata.sqlite"))
    ask_parser.add_argument("--question", type=str, required=True)
    ask_parser.add_argument("--chunk-size", type=int, default=1600)
    ask_parser.add_argument("--overlap", type=int, default=120)
    ask_parser.add_argument("--chunk-mode", choices=["local", "llm"], default="local", help="local=本地规则切片；llm=LLM语义切片")
    ask_parser.add_argument("--answer-mode", choices=["llm", "extractive"], default="llm", help="llm=调用LLM回答；extractive=直接返回检索片段")
    ask_parser.add_argument("--candidate-k", type=int, default=20)
    ask_parser.add_argument("--top-k", type=int, default=3)
    ask_parser.add_argument("--rrf-k", type=int, default=60)

    eval_parser = subparsers.add_parser("benchmark", help="对抽样评测集跑批量测试")
    eval_parser.add_argument("--corpus", type=Path, default=Path(r"..\PaDaS\corpus.jsonl"))
    eval_parser.add_argument("--dataset", type=Path, default=Path(r"..\MyData\webfaq_50_test.jsonl"))
    eval_parser.add_argument("--index", type=Path, default=Path(r"..\MyData\rag_index.faiss"))
    eval_parser.add_argument("--db", type=Path, default=Path(r"..\MyData\rag_metadata.sqlite"))
    eval_parser.add_argument("--chunk-size", type=int, default=1600)
    eval_parser.add_argument("--overlap", type=int, default=120)
    eval_parser.add_argument("--chunk-mode", choices=["local", "llm"], default="local", help="local=本地规则切片；llm=LLM语义切片")
    eval_parser.add_argument("--answer-mode", choices=["llm", "extractive"], default="llm", help="llm=调用LLM回答；extractive=直接返回检索片段")
    eval_parser.add_argument("--candidate-k", type=int, default=20)
    eval_parser.add_argument("--top-k", type=int, default=3)
    eval_parser.add_argument("--rrf-k", type=int, default=60)
    eval_parser.add_argument("--output", type=Path, default=Path(r"..\MyData\webfaq_50_test_llmrag_results.jsonl"))

    return parser.parse_args()


# 主入口。
def main() -> None:
    args = parse_args()
    if args.command == "build-dataset":
        build_dataset(args.source_dir, args.output_dir, args.sample_size, args.seed, args.split)
    elif args.command == "build-index":
        build_index(args.corpus, args.index, args.db, args.chunk_size, args.overlap, args.chunk_mode, args.chunk_cache_dir, args.embedding_cache_dir, args.force_rebuild)
    elif args.command == "ask":
        run_single_question(args.corpus, args.question, args.chunk_size, args.overlap, args.top_k, args.candidate_k, args.rrf_k, args.chunk_mode, args.answer_mode, args.index, args.db)
    elif args.command == "benchmark":
        evaluate_benchmark(args.corpus, args.dataset, args.chunk_size, args.overlap, args.top_k, args.candidate_k, args.rrf_k, args.chunk_mode, args.answer_mode, args.index, args.db, args.output)
    else:
        raise ValueError(f"未知命令: {args.command}")


if __name__ == "__main__":
    main()
