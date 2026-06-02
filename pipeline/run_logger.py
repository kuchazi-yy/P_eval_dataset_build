"""Structured run logging for EvalForge batch pipelines."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict


# 功能：生成可读的本次运行 ID。
def create_run_id(prefix: str = "run") -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}-{stamp}"


# 功能：返回 run_id 对应的 JSONL 日志路径。
def run_log_path(root: Path, run_id: str) -> Path:
    return root / "reports" / "runs" / f"{run_id}.jsonl"


# 功能：追加一条结构化运行事件。
def append_run_event(root: Path, run_id: str, event: Dict[str, Any]) -> Path:
    path = run_log_path(root, run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **event,
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return path
