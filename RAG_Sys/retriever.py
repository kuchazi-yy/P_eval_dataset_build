"""本地 embedding 召回 + SQLite FTS5 BM25 召回 + RRF + 本地 rerank 检索模块。

当前版本接入：
- SQLite metadata store：保存 chunk 元信息；
- SQLite FTS5：用 bm25() 做关键词召回；
- npy/numpy vector store：保存/加载本地哈希向量索引；
- RRF：融合向量召回和 BM25 召回；
- 本地 rerank：对融合候选做最终重排，不依赖大模型 API。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import List

import numpy as np

from local_retrieval import DEFAULT_EMBED_DIM, local_embedding, local_rerank
from metadata_store import MetadataStore
from vector_store import VectorStore


class HybridRetriever:
    """先并行做本地 embedding 和 BM25 召回，再用 RRF 融合，最后本地重排。"""

    def __init__(self, chunk_records: List[dict] | None = None, cache_dir: Path | str = ".cache/embeddings") -> None:
        self.chunk_records = chunk_records or []
        self.chunk_texts = [item["chunk_text"] for item in self.chunk_records]
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_matrix: np.ndarray | None = None
        self.vector_store: VectorStore | None = None
        self.metadata_store: MetadataStore | None = None

    def _embedding_cache_path(self) -> Path:
        payload = json.dumps(
            [{"chunk_id": item.get("chunk_id"), "text": item.get("chunk_text", "")} for item in self.chunk_records],
            ensure_ascii=False,
            sort_keys=True,
        )
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
        return self.cache_dir / f"chunk_embeddings_{digest}.npy"

    def fit(self, batch_size: int = 64, force_rebuild: bool = False) -> "HybridRetriever":
        cache_path = self._embedding_cache_path()
        if cache_path.exists() and not force_rebuild:
            self.embedding_matrix = np.load(cache_path)
            return self

        vectors: List[List[float]] = []
        for start in range(0, len(self.chunk_texts), batch_size):
            batch = self.chunk_texts[start : start + batch_size]
            vectors.extend(local_embedding(batch))
        self.embedding_matrix = np.asarray(vectors, dtype=np.float32)
        np.save(cache_path, self.embedding_matrix)
        return self

    def save_index(self, index_path: Path | str, db_path: Path | str | None = None) -> None:
        """保存 FAISS/numpy 向量索引与 SQLite 元数据。"""
        if self.embedding_matrix is None:
            raise RuntimeError("请先调用 fit() 构建 embedding 索引")
        index_path = Path(index_path)
        db_path = Path(db_path) if db_path else index_path.with_suffix(".sqlite")
        vectors_path = index_path.with_suffix(".npy")

        metadata = MetadataStore(db_path)
        records_with_ids = metadata.replace_chunks(self.chunk_records)
        metadata.set_manifest(
            "rag_index",
            {
                "index_path": str(index_path),
                "vectors_path": str(vectors_path),
                "db_path": str(db_path),
                "chunk_count": len(records_with_ids),
                "embedding_dim": int(self.embedding_matrix.shape[1]) if self.embedding_matrix.ndim == 2 else 0,
                "embedding_backend": "local_hash",
                "embedding_dim_config": DEFAULT_EMBED_DIM,
                "rerank_backend": "local_score",
            },
        )

        vector_store = VectorStore(index_path=index_path, vectors_path=vectors_path).build(self.embedding_matrix)
        vector_store.save()

        self.chunk_records = records_with_ids
        self.vector_store = vector_store
        self.metadata_store = metadata

    @classmethod
    def load_index(cls, index_path: Path | str, db_path: Path | str | None = None) -> "HybridRetriever":
        index_path = Path(index_path)
        db_path = Path(db_path) if db_path else index_path.with_suffix(".sqlite")
        vector_store = VectorStore(index_path=index_path, vectors_path=index_path.with_suffix(".npy")).load()
        metadata_store = MetadataStore(db_path)
        manifest = metadata_store.get_manifest("rag_index") or {}
        backend = manifest.get("embedding_backend")
        if backend and backend != "local_hash":
            raise RuntimeError(f"索引 embedding_backend={backend}，当前需要 local_hash，请使用 --force-rebuild 重建索引")
        if not backend and vector_store.vectors is not None and vector_store.vectors.ndim == 2:
            dim = int(vector_store.vectors.shape[1])
            if dim != DEFAULT_EMBED_DIM:
                raise RuntimeError(f"旧索引缺少本地 embedding 标识且向量维度为 {dim}，当前需要 {DEFAULT_EMBED_DIM}，请使用 --force-rebuild 重建索引")
        obj = cls([])
        obj.vector_store = vector_store
        obj.metadata_store = metadata_store
        obj.embedding_matrix = vector_store.vectors
        return obj

    def _embedding_recall(self, query: str, candidate_k: int = 20) -> List[dict]:
        if self.vector_store is not None and self.metadata_store is not None:
            query_vec = np.asarray(local_embedding(query)[0], dtype=np.float32)
            scores, vector_ids = self.vector_store.search(query_vec, top_k=candidate_k)
            valid_ids = [int(i) for i in vector_ids if int(i) >= 0]
            score_by_id = {int(i): float(s) for s, i in zip(scores, vector_ids) if int(i) >= 0}
            candidates = self.metadata_store.get_chunks_by_vector_ids(valid_ids)
            for item in candidates:
                item["embedding_score"] = score_by_id.get(int(item["vector_id"]), 0.0)
                item["embedding_rank"] = valid_ids.index(int(item["vector_id"])) + 1 if int(item["vector_id"]) in valid_ids else 0
                item["fused_score"] = item["embedding_score"]
            return candidates

        if self.embedding_matrix is None:
            raise RuntimeError("请先调用 fit() 或 load_index()")
        if len(self.chunk_records) == 0:
            return []
        query_vec = np.asarray(local_embedding(query)[0], dtype=np.float32)
        matrix = self.embedding_matrix
        query_norm = np.linalg.norm(query_vec) + 1e-8
        matrix_norm = np.linalg.norm(matrix, axis=1) + 1e-8
        scores = matrix @ query_vec / (matrix_norm * query_norm)
        top_n = min(candidate_k, len(scores))
        if top_n <= 0:
            return []
        top_indices = np.argpartition(-scores, top_n - 1)[:top_n]
        ordered = top_indices[np.argsort(-scores[top_indices])]
        candidates: List[dict] = []
        for idx in ordered:
            item = dict(self.chunk_records[int(idx)])
            item["embedding_score"] = float(scores[int(idx)])
            item["embedding_rank"] = len(candidates) + 1
            item["fused_score"] = item["embedding_score"]
            candidates.append(item)
        return candidates

    def _bm25_recall(self, query: str, candidate_k: int = 20) -> List[dict]:
        if self.metadata_store is None:
            return []
        return self.metadata_store.search_bm25(query, top_k=candidate_k)

    def _rrf_fuse(self, embedding_hits: List[dict], bm25_hits: List[dict], top_k: int, rrf_k: int) -> List[dict]:
        by_vector_id: dict[int, dict] = {}

        for rank, item in enumerate(embedding_hits, start=1):
            vector_id = int(item.get("vector_id", rank - 1))
            merged = by_vector_id.setdefault(vector_id, dict(item))
            merged["embedding_rank"] = rank
            merged["embedding_score"] = float(item.get("embedding_score", 0.0))
            merged["rrf_score"] = float(merged.get("rrf_score", 0.0)) + 1.0 / (rrf_k + rank)
            merged["recall_sources"] = sorted(set(merged.get("recall_sources", []) + ["embedding"]))

        for rank, item in enumerate(bm25_hits, start=1):
            vector_id = int(item.get("vector_id", rank - 1))
            merged = by_vector_id.setdefault(vector_id, dict(item))
            merged["bm25_rank"] = rank
            merged["bm25_score"] = float(item.get("bm25_score", 0.0))
            merged["rrf_score"] = float(merged.get("rrf_score", 0.0)) + 1.0 / (rrf_k + rank)
            merged["recall_sources"] = sorted(set(merged.get("recall_sources", []) + ["bm25"]))

        fused = list(by_vector_id.values())
        fused.sort(
            key=lambda item: (
                -float(item.get("rrf_score", 0.0)),
                int(item.get("embedding_rank", 10**9)),
                int(item.get("bm25_rank", 10**9)),
            )
        )
        return fused[:top_k]

    def retrieve(self, query: str, candidate_k: int = 20, top_k: int = 3, rrf_k: int = 60) -> List[dict]:
        embedding_hits = self._embedding_recall(query, candidate_k=candidate_k)
        bm25_hits = self._bm25_recall(query, candidate_k=candidate_k)
        candidates = self._rrf_fuse(embedding_hits, bm25_hits, top_k=candidate_k, rrf_k=rrf_k)
        reranked = local_rerank(query, candidates, top_k=top_k)
        for idx, item in enumerate(reranked, start=1):
            item["rerank_rank"] = idx
            item["fused_score"] = float(item.get("rrf_score", item.get("rerank_score", item.get("embedding_score", 0.0))))
        return reranked
