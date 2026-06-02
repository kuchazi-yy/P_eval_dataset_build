"""SQLite 元数据存储。

用于保存 chunk 元信息和索引 manifest。向量本体交给 FAISS / npy 文件保存，
SQLite 只负责可查询、可追溯的结构化元数据。
"""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Iterable, List


class MetadataStore:
    """轻量 SQLite metadata store。"""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.init_schema()

    def close(self) -> None:
        self.conn.close()

    def init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                vector_id INTEGER PRIMARY KEY,
                chunk_id TEXT NOT NULL UNIQUE,
                doc_id INTEGER NOT NULL,
                title TEXT,
                semantic_title TEXT,
                chunk_index INTEGER,
                chunk_text TEXT NOT NULL,
                source_text TEXT
            );

            CREATE TABLE IF NOT EXISTS manifests (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )
        self.ensure_fts_schema(drop_existing=False)
        self.ensure_fts_ready()
        self.conn.commit()

    def ensure_fts_schema(self, drop_existing: bool = False) -> None:
        """创建 FTS5 表，优先使用 trigram tokenizer 以提升中文检索效果。"""
        if drop_existing:
            self.conn.execute("DROP TABLE IF EXISTS chunks_fts")
        elif self._fts_table_exists():
            return
        try:
            self.conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    doc_id UNINDEXED,
                    title,
                    semantic_title,
                    chunk_text,
                    content='',
                    tokenize='trigram'
                )
                """
            )
            self.set_manifest("fts_tokenizer", {"tokenizer": "trigram"})
        except sqlite3.OperationalError:
            self.conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    doc_id UNINDEXED,
                    title,
                    semantic_title,
                    chunk_text,
                    content=''
                )
                """
            )
            self.set_manifest("fts_tokenizer", {"tokenizer": "default"})

    def _fts_table_exists(self) -> bool:
        row = self.conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'chunks_fts'"
        ).fetchone()
        return row is not None

    def _fts_table_sql(self) -> str:
        row = self.conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'chunks_fts'"
        ).fetchone()
        return str(row["sql"] if row and row["sql"] else "")

    def _supports_trigram(self) -> bool:
        try:
            self.conn.execute("CREATE VIRTUAL TABLE temp.__fts_probe USING fts5(text, tokenize='trigram')")
            self.conn.execute("DROP TABLE temp.__fts_probe")
            return True
        except sqlite3.OperationalError:
            return False

    def replace_chunks(self, chunk_records: Iterable[dict]) -> List[dict]:
        """清空并写入 chunk 元数据，返回带 vector_id 的 chunk 记录。"""
        records: List[dict] = []
        self.ensure_fts_schema(drop_existing=True)
        self.conn.execute("DELETE FROM chunks")
        self.conn.execute("DELETE FROM chunks_fts")
        for vector_id, item in enumerate(chunk_records):
            record = dict(item)
            record["vector_id"] = vector_id
            title = record.get("title", "")
            semantic_title = record.get("semantic_title", "")
            chunk_text = record.get("chunk_text", "")
            self.conn.execute(
                """
                INSERT INTO chunks (
                    vector_id, chunk_id, doc_id, title, semantic_title,
                    chunk_index, chunk_text, source_text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    vector_id,
                    str(record.get("chunk_id", "")),
                    int(record.get("doc_id", 0)),
                    title,
                    semantic_title,
                    int(record.get("chunk_index", 0)),
                    chunk_text,
                    record.get("source_text", ""),
                ),
            )
            self.conn.execute(
                """
                INSERT INTO chunks_fts(rowid, chunk_id, doc_id, title, semantic_title, chunk_text)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    vector_id,
                    str(record.get("chunk_id", "")),
                    int(record.get("doc_id", 0)),
                    title,
                    semantic_title,
                    chunk_text,
                ),
            )
            records.append(record)
        self.conn.commit()
        return records

    def rebuild_fts_from_chunks(self, drop_existing: bool = True) -> None:
        """从 chunks 表重建 FTS5 检索表。"""
        self.ensure_fts_schema(drop_existing=drop_existing)
        self.conn.execute("DELETE FROM chunks_fts")
        rows = self.conn.execute(
            """
            SELECT vector_id, chunk_id, doc_id, title, semantic_title, chunk_text
            FROM chunks
            ORDER BY vector_id
            """
        ).fetchall()
        for row in rows:
            self.conn.execute(
                """
                INSERT INTO chunks_fts(rowid, chunk_id, doc_id, title, semantic_title, chunk_text)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    int(row["vector_id"]),
                    row["chunk_id"],
                    int(row["doc_id"]),
                    row["title"],
                    row["semantic_title"],
                    row["chunk_text"],
                ),
            )
        self.conn.commit()

    def ensure_fts_ready(self) -> None:
        """旧 SQLite 元数据库缺少 FTS 数据时自动补建。"""
        try:
            chunk_count = self.count_chunks()
            fts_count = int(self.conn.execute("SELECT COUNT(*) AS n FROM chunks_fts").fetchone()["n"])
        except sqlite3.OperationalError:
            self.rebuild_fts_from_chunks(drop_existing=True)
            return
        if chunk_count > 0 and self._supports_trigram() and "trigram" not in self._fts_table_sql().lower():
            self.rebuild_fts_from_chunks(drop_existing=True)
            return
        if chunk_count > 0 and fts_count != chunk_count:
            self.rebuild_fts_from_chunks(drop_existing=True)

    def get_chunks_by_vector_ids(self, vector_ids: Iterable[int]) -> List[dict]:
        ids = [int(i) for i in vector_ids]
        if not ids:
            return []
        placeholders = ",".join("?" for _ in ids)
        rows = self.conn.execute(
            f"SELECT * FROM chunks WHERE vector_id IN ({placeholders})",
            ids,
        ).fetchall()
        by_id = {int(row["vector_id"]): dict(row) for row in rows}
        return [by_id[i] for i in ids if i in by_id]

    def count_chunks(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()
        return int(row["n"])

    def search_bm25(self, query: str, top_k: int = 20) -> List[dict]:
        """使用 SQLite FTS5 的 bm25() 对 chunk 做关键词召回。"""
        normalized = " ".join(str(query).split())
        if not normalized:
            return []
        match_queries = self._build_fts_match_queries(normalized)
        rows = []
        for match_query in match_queries:
            try:
                rows = self.conn.execute(
                    """
                    SELECT
                        c.*,
                        bm25(chunks_fts) AS bm25_raw_score
                    FROM chunks_fts
                    JOIN chunks c ON c.vector_id = chunks_fts.rowid
                    WHERE chunks_fts MATCH ?
                    ORDER BY bm25(chunks_fts)
                    LIMIT ?
                    """,
                    (match_query, int(top_k)),
                ).fetchall()
            except sqlite3.OperationalError:
                continue
            if rows:
                break
        results: List[dict] = []
        for rank, row in enumerate(rows, start=1):
            item = dict(row)
            raw_score = float(item.pop("bm25_raw_score", 0.0))
            item["bm25_rank"] = rank
            item["bm25_score"] = -raw_score
            results.append(item)
        return results

    def _build_fts_match_queries(self, query: str) -> List[str]:
        """为 FTS5 构造查询语句，优先使用中文友好的 trigram OR 查询。"""
        compact = re.sub(r"\s+", "", query)
        compact = re.sub(r"[\"'`]", " ", compact)
        queries: List[str] = []
        if len(compact) >= 3:
            grams = []
            seen = set()
            for idx in range(0, len(compact) - 2):
                gram = compact[idx:idx + 3]
                if gram in seen:
                    continue
                seen.add(gram)
                grams.append(f'"{gram}"')
                if len(grams) >= 24:
                    break
            if grams:
                queries.append(" OR ".join(grams))
        safe_query = query.replace('"', " ")
        queries.append(f'"{safe_query}"')
        queries.append(safe_query)
        return queries

    def set_manifest(self, key: str, value: dict) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO manifests(key, value) VALUES (?, ?)",
            (key, json.dumps(value, ensure_ascii=False)),
        )
        self.conn.commit()

    def get_manifest(self, key: str) -> dict | None:
        row = self.conn.execute("SELECT value FROM manifests WHERE key = ?", (key,)).fetchone()
        if row is None:
            return None
        return json.loads(row["value"])
