"""评测集管理 CRUD 数据库复检。"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List


# 初始化最小测试数据库 schema。
def init_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS eval_cases (
                case_id TEXT PRIMARY KEY,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                status TEXT NOT NULL,
                version TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                case_id TEXT NOT NULL,
                action TEXT NOT NULL,
                old_status TEXT,
                new_status TEXT,
                created_at TEXT NOT NULL
            )
            """
        )


# 写入审计日志，证明数据库状态真实变化。
def add_audit(conn: sqlite3.Connection, case_id: str, action: str, old_status: str | None, new_status: str | None) -> None:
    conn.execute(
        "INSERT INTO audit_logs(case_id, action, old_status, new_status, created_at) VALUES (?, ?, ?, ?, ?)",
        (case_id, action, old_status, new_status, datetime.now(timezone.utc).isoformat()),
    )


# 查询单条 case。
def fetch_case(conn: sqlite3.Connection, case_id: str) -> Dict[str, Any] | None:
    row = conn.execute("SELECT case_id, question, answer, status, version FROM eval_cases WHERE case_id=?", (case_id,)).fetchone()
    if not row:
        return None
    return {"case_id": row[0], "question": row[1], "answer": row[2], "status": row[3], "version": row[4]}


# 执行最小 CRUD 和发布回滚复检。
def run_crud_checks(db_path: Path, records: List[Dict[str, Any]], version: str = "v-ci") -> Dict[str, Any]:
    init_db(db_path)
    sample = records[0] if records else {"case_id": "db-test-001", "question": "测试问题", "answer": "测试答案"}
    case_id = f"verify-{sample.get('case_id', 'case-001')}"
    question = str(sample.get("question", "测试问题"))
    answer = str(sample.get("answer", "测试答案"))
    checks: List[Dict[str, Any]] = []
    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM eval_cases WHERE case_id=?", (case_id,))
        conn.execute("DELETE FROM audit_logs WHERE case_id=?", (case_id,))

        conn.execute(
            "INSERT INTO eval_cases(case_id, question, answer, status, version, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            (case_id, question, answer, "candidate", version, datetime.now(timezone.utc).isoformat()),
        )
        add_audit(conn, case_id, "create", None, "candidate")
        checks.append(assert_case(conn, case_id, "candidate", "create"))

        conn.execute("UPDATE eval_cases SET answer=?, status=?, updated_at=? WHERE case_id=?", (answer + "（已更新）", "reviewed", datetime.now(timezone.utc).isoformat(), case_id))
        add_audit(conn, case_id, "update", "candidate", "reviewed")
        checks.append(assert_case(conn, case_id, "reviewed", "update"))

        conn.execute("UPDATE eval_cases SET status=?, updated_at=? WHERE case_id=?", ("released", datetime.now(timezone.utc).isoformat(), case_id))
        add_audit(conn, case_id, "release", "reviewed", "released")
        checks.append(assert_case(conn, case_id, "released", "release"))

        conn.execute("UPDATE eval_cases SET status=?, updated_at=? WHERE case_id=?", ("reviewed", datetime.now(timezone.utc).isoformat(), case_id))
        add_audit(conn, case_id, "rollback", "released", "reviewed")
        checks.append(assert_case(conn, case_id, "reviewed", "rollback"))

        conn.execute("DELETE FROM eval_cases WHERE case_id=?", (case_id,))
        add_audit(conn, case_id, "delete", "reviewed", None)
        checks.append({"step": "delete", "passed": fetch_case(conn, case_id) is None})

        audit_count = conn.execute("SELECT COUNT(*) FROM audit_logs WHERE case_id=?", (case_id,)).fetchone()[0]
        checks.append({"step": "audit_log", "passed": audit_count >= 5, "audit_count": audit_count})

    passed = sum(1 for item in checks if item.get("passed"))
    return {
        "stage": "P0-db-crud-verify",
        "db_path": str(db_path),
        "summary": {"checks": len(checks), "passed": passed, "failed": len(checks) - passed, "pass_rate": round(passed / len(checks), 4) if checks else 0.0},
        "checks": checks,
    }


# 断言数据库中的 case 状态是否符合预期。
def assert_case(conn: sqlite3.Connection, case_id: str, expected_status: str, step: str) -> Dict[str, Any]:
    row = fetch_case(conn, case_id)
    return {
        "step": step,
        "passed": bool(row and row.get("status") == expected_status),
        "expected_status": expected_status,
        "actual": row,
    }


# 保存数据库复检报告。
def save_db_report(report: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
