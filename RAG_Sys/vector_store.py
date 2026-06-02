"""FAISS 向量索引封装。

优先使用 faiss-cpu；若当前 Python 环境未安装 faiss，则退化为 numpy 暴力检索，
保证 MVP 在未安装依赖时仍可运行和验证。
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np

try:  # pragma: no cover - 是否可用取决于本地环境
    import faiss  # type: ignore
except Exception:  # pragma: no cover
    faiss = None


class VectorStore:
    """向量索引存取与 top-k 搜索。"""

    def __init__(self, index_path: Path | str, vectors_path: Path | str | None = None) -> None:
        self.index_path = Path(index_path)
        self.vectors_path = Path(vectors_path) if vectors_path else self.index_path.with_suffix(".npy")
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.vectors_path.parent.mkdir(parents=True, exist_ok=True)
        self.index = None
        self.vectors: np.ndarray | None = None
        self.backend = "faiss" if faiss is not None else "numpy"

    @staticmethod
    def normalize(vectors: np.ndarray) -> np.ndarray:
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-8
        return arr / norms

    def build(self, vectors: np.ndarray) -> "VectorStore":
        normalized = self.normalize(vectors)
        self.vectors = normalized
        if faiss is not None:
            dim = normalized.shape[1]
            index = faiss.IndexFlatIP(dim)
            index.add(normalized)
            self.index = index
        return self

    def save(self) -> None:
        if self.vectors is None:
            raise RuntimeError("请先 build() 再保存向量索引")
        np.save(self.vectors_path, self.vectors)
        if faiss is not None and self.index is not None:
            faiss.write_index(self.index, str(self.index_path))

    def load(self) -> "VectorStore":
        self.vectors = np.load(self.vectors_path)
        if faiss is not None and self.index_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            self.backend = "faiss"
        else:
            self.index = None
            self.backend = "numpy"
        return self

    def search(self, query_vector: np.ndarray, top_k: int) -> Tuple[np.ndarray, np.ndarray]:
        if self.vectors is None:
            raise RuntimeError("向量索引尚未 build/load")
        query = self.normalize(np.asarray(query_vector, dtype=np.float32))
        top_n = min(int(top_k), len(self.vectors))
        if top_n <= 0:
            return np.asarray([], dtype=np.float32), np.asarray([], dtype=np.int64)

        if faiss is not None and self.index is not None:
            scores, ids = self.index.search(query, top_n)
            return scores[0], ids[0]

        scores = self.vectors @ query[0]
        top_indices = np.argpartition(-scores, top_n - 1)[:top_n]
        ordered = top_indices[np.argsort(-scores[top_indices])]
        return scores[ordered], ordered.astype(np.int64)
