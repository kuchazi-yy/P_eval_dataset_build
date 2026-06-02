"""Build replacement tasks from stale cases."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from pipeline.schema import save_jsonl


# 功能：安全读取 JSON 文件。
def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


# 功能：把难度提升一个等级。
def upgrade_difficulty(value: str) -> str:
    order = ["easy", "medium", "hard", "adversarial"]
    value = value if value in order else "medium"
    return order[min(order.index(value) + 1, len(order) - 1)]


# 功能：把 stale case 转为同语义替换任务。
def stale_to_replacement_task(item: Dict[str, Any]) -> Dict[str, Any]:
    old_difficulty = str(item.get("difficulty", item.get("vote_result", {}).get("difficulty", "medium")))
    return {
        "case_id": f"replacement-task-{item.get('case_id', '')}",
        "parent_case_id": item.get("case_id", ""),
        "question": item.get("question", ""),
        "answer": item.get("answer", ""),
        "evidence": item.get("evidence", []),
        "difficulty": upgrade_difficulty(old_difficulty),
        "scenario": "stale_replacement",
        "tags": ["stale-replacement", "needs-llm-or-human-rewrite"],
        "source": "stale-policy",
        "variant": "replacement_task",
        "rewrite_instruction": "保持答案语义一致，增加限定条件、证据定位或干扰信息，使样本更难且更有区分度。",
        "stale_reasons": item.get("stale_reasons", []),
    }


# 功能：构建 replacement 任务列表和摘要报告。
def build_replacement_plan(root: Path) -> Dict[str, Any]:
    stale_report = load_json(root / "reports" / "stale_report.json")
    tasks = [stale_to_replacement_task(item) for item in stale_report.get("stale_cases", [])]
    output_path = root / "data" / "replacement_tasks.jsonl"
    save_jsonl(tasks, output_path)
    return {
        "stage": "P1-stale-replacement-plan",
        "summary": {"replacement_tasks": len(tasks), "source_stale_cases": len(stale_report.get("stale_cases", []))},
        "output_path": str(output_path),
        "tasks": tasks,
    }


# 功能：保存 replacement 计划报告。
def save_replacement_plan(report: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
