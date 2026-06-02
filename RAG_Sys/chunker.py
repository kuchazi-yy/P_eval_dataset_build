"""LLM 语义切分与 chunk 构建模块。"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import List

from config import load_llm_settings
from llm_client import LLMConfigError, chat_json

CHUNK_MODE_LOCAL = "local"
CHUNK_MODE_LLM = "llm"
CHUNK_MODES = {CHUNK_MODE_LOCAL, CHUNK_MODE_LLM}


# 规范化文本，去掉多余空白，降低噪声。
def normalize_text(text: str) -> str:
    return " ".join(text.replace("\u3000", " ").split())


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


class LLMSemanticChunker:
    """按指定模式切片，并用本地文件缓存避免重复切分。

    默认使用本地规则切片；当 mode=llm 时才调用 LLM 语义切片。
    """

    def __init__(
        self,
        cache_dir: Path | str = ".cache/chunks",
        max_chars: int = 1600,
        overlap: int = 120,
        mode: str | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_chars = max(100, int(max_chars))
        self.overlap = max(0, min(int(overlap), self.max_chars // 2))
        self.mode = (mode or os.getenv("RAG_CHUNK_MODE", CHUNK_MODE_LOCAL)).strip().lower()
        if self.mode not in CHUNK_MODES:
            raise ValueError(f"未知切片模式: {self.mode}，可选值: {sorted(CHUNK_MODES)}")

    def _cache_path(self, doc_id: int, text: str) -> Path:
        cache_key = f"{self.mode}:{self.max_chars}:{self.overlap}:{text}"
        digest = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:16]
        return self.cache_dir / f"{doc_id}_{self.mode}_{digest}.json"

    # 使用本地规则切片：优先按中英文句末标点聚合，超长片段再按字符窗口切分。
    def _local_split(self, text: str) -> List[dict]:
        chunks: List[dict] = []
        sentences = [item.strip() for item in re.split(r"(?<=[。！？!?；;])", text) if item.strip()]
        if not sentences:
            sentences = [text]

        current = ""
        for sentence in sentences:
            if len(sentence) > self.max_chars:
                if current:
                    self._append_local_chunk(chunks, current)
                    current = ""
                self._split_long_text(chunks, sentence)
                continue
            candidate = f"{current}{sentence}" if current else sentence
            if len(candidate) <= self.max_chars:
                current = candidate
            else:
                self._append_local_chunk(chunks, current)
                current = self._with_overlap(chunks[-1]["chunk_text"], sentence)

        if current:
            self._append_local_chunk(chunks, current)
        return chunks

    # 写入一个本地切片结果。
    def _append_local_chunk(self, chunks: List[dict], chunk_text: str) -> None:
        normalized = normalize_text(chunk_text)
        if not normalized:
            return
        chunks.append(
            {
                "chunk_index": len(chunks),
                "semantic_title": "local-rule",
                "chunk_text": normalized,
            }
        )

    # 为相邻 chunk 增加可配置字符重叠。
    def _with_overlap(self, previous_text: str, next_text: str) -> str:
        if self.overlap <= 0:
            return next_text
        prefix = previous_text[-self.overlap:]
        return f"{prefix}{next_text}"

    # 对超过 chunk_size 的长文本使用滑动窗口切分。
    def _split_long_text(self, chunks: List[dict], text: str) -> None:
        step = max(1, self.max_chars - self.overlap)
        start = 0
        while start < len(text):
            self._append_local_chunk(chunks, text[start:start + self.max_chars])
            start += step

    # 调用 LLM 语义切片；失败时返回本地规则切片。
    def _llm_split(self, doc_id: int, title: str, text: str) -> List[dict]:
        settings = load_llm_settings()
        try:
            data = chat_json(
                [
                    {"role": "system", "content": "你是知识库语义切片器。只输出 JSON。"},
                    {
                        "role": "user",
                        "content": (
                            "请将文档按语义完整性切成若干片段，输出 JSON："
                            "{\"chunks\":[{\"title\":\"片段标题\",\"text\":\"片段正文\"}]}。"
                            f"每个片段建议不超过 {self.max_chars} 字，不能丢失关键信息。\n"
                            f"文档标题：{title}\n文档正文：{text}"
                        ),
                    },
                ],
                model=settings.chunk_model or None,
                temperature=0.0,
            )
            raw_chunks = data.get("chunks", []) if isinstance(data, dict) else []
            chunks: List[dict] = []
            for idx, item in enumerate(raw_chunks):
                chunk_text = normalize_text(str(item.get("text", "")))
                if not chunk_text:
                    continue
                chunks.append(
                    {
                        "chunk_index": idx,
                        "semantic_title": str(item.get("title", "")).strip(),
                        "chunk_text": chunk_text,
                    }
                )
            return chunks or self._local_split(text)
        except (LLMConfigError, TimeoutError) as exc:
            print(f"doc_id={doc_id} LLM切片失败，使用本地切片兜底: {exc}")
            return self._local_split(text)

    def split_document(self, doc_id: int, title: str, text: str) -> List[dict]:
        normalized = normalize_text(text)
        if not normalized:
            return []
        cache_path = self._cache_path(doc_id, normalized)
        if cache_path.exists():
            with cache_path.open("r", encoding="utf-8") as f:
                return json.load(f)

        chunks = self._local_split(normalized) if self.mode == CHUNK_MODE_LOCAL else self._llm_split(doc_id, title, normalized)
        with cache_path.open("w", encoding="utf-8") as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)
        return chunks


# 兼容旧调用：默认使用本地规则切分。
def split_text_into_chunks(text: str, chunk_size: int = 450, overlap: int = 80) -> List[str]:
    chunker = LLMSemanticChunker(max_chars=chunk_size, overlap=overlap, mode=CHUNK_MODE_LOCAL)
    chunks = chunker.split_document(0, "", text)
    return [item["chunk_text"] for item in chunks]


# 把 corpus 记录展开为 chunk 记录，便于统一检索。
def build_chunk_records(
    corpus_records: List[dict],
    chunk_size: int | None = None,
    overlap: int | None = None,
    cache_dir: Path | str = ".cache/chunks",
    chunk_mode: str | None = None,
) -> List[dict]:
    chunk_records: List[dict] = []
    resolved_chunk_size = chunk_size if chunk_size is not None else _env_int("RAG_CHUNK_SIZE", 1600)
    resolved_overlap = overlap if overlap is not None else _env_int("RAG_CHUNK_OVERLAP", 120)
    chunker = LLMSemanticChunker(cache_dir=cache_dir, max_chars=resolved_chunk_size, overlap=resolved_overlap, mode=chunk_mode)
    for doc in corpus_records:
        doc_id = int(doc["_id"])
        title = doc.get("title", "")
        text = doc.get("text", "")
        chunks = chunker.split_document(doc_id, title, text)
        for chunk in chunks:
            chunk_index = int(chunk.get("chunk_index", len(chunk_records)))
            chunk_records.append(
                {
                    "chunk_id": f"{doc_id}_{chunk_index}",
                    "doc_id": doc_id,
                    "title": title,
                    "semantic_title": chunk.get("semantic_title", ""),
                    "chunk_index": chunk_index,
                    "chunk_text": chunk.get("chunk_text", ""),
                    "source_text": text,
                }
            )
    return chunk_records
