"""本地 embedding 与 rerank 实现，不依赖大模型 API。"""

from __future__ import annotations

import hashlib
import math
import os
import re
from typing import Iterable, List

import numpy as np


DEFAULT_EMBED_DIM = int(os.getenv("RAG_LOCAL_EMBED_DIM", "2048"))


# 将文本拆成适合中英文混合检索的轻量 token。
def tokenize(text: str) -> list[str]:
    normalized = str(text).lower()
    words = re.findall(r"[a-z0-9_]+", normalized)
    chinese = re.findall(r"[\u4e00-\u9fff]", normalized)
    compact = re.sub(r"\s+", "", normalized)
    compact = re.sub(r"[^\w\u4e00-\u9fff]", "", compact)

    grams: list[str] = []
    for n in (2, 3):
        if len(compact) >= n:
            grams.extend(compact[idx : idx + n] for idx in range(0, len(compact) - n + 1))

    return words + chinese + grams


# 使用稳定哈希把 token 映射到固定维度稀疏向量。
def _hash_token(token: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "little", signed=False)
    index = value % dim
    sign = 1.0 if ((value >> 63) & 1) == 0 else -1.0
    return index, sign


# 构造单条文本的本地哈希 embedding。
def local_embedding_one(text: str, dim: int = DEFAULT_EMBED_DIM) -> list[float]:
    vector = np.zeros(dim, dtype=np.float32)
    tokens = tokenize(text)
    if not tokens:
        return vector.tolist()

    for token in tokens:
        index, sign = _hash_token(token, dim)
        vector[index] += sign

    norm = np.linalg.norm(vector)
    if norm > 0:
        vector /= norm
    return vector.tolist()


# 批量构造本地哈希 embedding，接口兼容原 llm_client.embedding。
def local_embedding(texts: str | list[str], dim: int = DEFAULT_EMBED_DIM) -> list[list[float]]:
    input_texts = [texts] if isinstance(texts, str) else texts
    return [local_embedding_one(text, dim=dim) for text in input_texts]


# 计算 query 与候选文本的词面重合度。
def lexical_overlap(query_tokens: set[str], candidate_text: str) -> float:
    candidate_tokens = set(tokenize(candidate_text))
    if not query_tokens or not candidate_tokens:
        return 0.0
    return len(query_tokens & candidate_tokens) / math.sqrt(len(query_tokens) * len(candidate_tokens))


# 将排名转为平滑分数。
def reciprocal_rank(rank: object, k: int = 60) -> float:
    try:
        value = int(rank)
    except (TypeError, ValueError):
        return 0.0
    if value <= 0:
        return 0.0
    return 1.0 / (k + value)


# 本地 rerank：综合 RRF、向量分数、BM25 排名和词面重合度。
def local_rerank(query: str, candidates: List[dict], top_k: int = 3) -> List[dict]:
    if not candidates:
        return []

    query_tokens = set(tokenize(query))
    reranked: list[dict] = []
    for item in candidates:
        updated = dict(item)
        text = " ".join(
            [
                str(updated.get("title", "")),
                str(updated.get("semantic_title", "")),
                str(updated.get("chunk_text", "")),
            ]
        )
        overlap_score = lexical_overlap(query_tokens, text)
        rrf_score = float(updated.get("rrf_score", 0.0))
        embedding_score = float(updated.get("embedding_score", 0.0))
        rank_score = reciprocal_rank(updated.get("embedding_rank")) + reciprocal_rank(updated.get("bm25_rank"))
        source_bonus = 0.02 * len(set(updated.get("recall_sources", [])))
        rerank_score = (2.5 * rrf_score) + (0.8 * embedding_score) + overlap_score + rank_score + source_bonus

        updated["rerank_score"] = float(rerank_score)
        updated["rerank_reason"] = "local lexical/vector rerank"
        reranked.append(updated)

    reranked.sort(
        key=lambda row: (
            -float(row.get("rerank_score", 0.0)),
            int(row.get("embedding_rank", 10**9)),
            int(row.get("bm25_rank", 10**9)),
            int(row.get("doc_id", 0)),
        )
    )
    return reranked[:top_k]
