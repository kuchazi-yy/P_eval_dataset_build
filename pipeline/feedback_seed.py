"""Convert feedback candidates into next-round seed cases."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from pipeline.schema import load_jsonl, save_jsonl


# 功能：把 feedback candidate 转换成 seed case。
def feedback_to_seed(item: Dict[str, Any]) -> Dict[str, Any]:
    case_id = str(item.get("case_id", ""))
    return {
        "case_id": f"seed-from-{case_id}",
        "question": item.get("question", ""),
        "answer": item.get("answer", ""),
        "evidence": item.get("evidence", []),
        "difficulty": item.get("difficulty", "hard"),
        "scenario": item.get("scenario", "feedback_seed"),
        "tags": sorted(set(["feedback-seed", str(item.get("badcase_type", "unknown"))] + list(item.get("tags", [])))),
        "source": "feedback-loop",
        "parent_case_id": item.get("parent_case_id", ""),
        "feedback_reason": item.get("feedback_reason", {}),
    }


# 功能：过滤可作为下一轮 seed 的候选。
def build_seed_rows(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for item in candidates:
        question = str(item.get("question", "")).strip()
        if not question:
            continue
        rows.append(feedback_to_seed(item))
    return rows


# 功能：生成下一轮 seed JSONL 和报告。
def build_feedback_seed_file(root: Path, output_path: Path) -> Dict[str, Any]:
    candidates = load_jsonl(root / "data" / "feedback_candidates.jsonl")
    rows = build_seed_rows(candidates)
    save_jsonl(rows, output_path)
    type_counts: Dict[str, int] = {}
    for item in rows:
        for tag in item.get("tags", []):
            if tag == "feedback-seed":
                continue
            type_counts[tag] = type_counts.get(tag, 0) + 1
    return {
        "stage": "P1-feedback-to-seed",
        "summary": {"feedback_candidates": len(candidates), "seed_cases": len(rows), "type_counts": type_counts},
        "output_path": str(output_path),
    }


# 功能：保存 feedback seed 报告。
def save_feedback_seed_report(report: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
