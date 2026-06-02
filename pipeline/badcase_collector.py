"""Badcase collector for EvalForge.

将模型失败、人工拒绝或 judge 低分样本整理成 seed 回流候选，
用于下一轮扩充和修复评测集覆盖面。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


def collect_badcases(records: List[Dict[str, Any]], score_threshold: float = 0.6) -> Dict[str, Any]:
    badcases: List[Dict[str, Any]] = []
    for record in records:
        review_status = str(record.get("review_status", ""))
        verdict = str(record.get("verdict", ""))
        score = float(record.get("final_score", record.get("model_score", 1.0)) or 0.0)
        reasons = []
        if review_status == "rejected":
            reasons.append("review_rejected")
        if verdict in {"review", "reject"}:
            reasons.append(f"judge_{verdict}")
        if score < score_threshold:
            reasons.append("score_below_threshold")
        if reasons:
            badcases.append(
                {
                    "case_id": record.get("case_id", ""),
                    "question": record.get("question", ""),
                    "answer": record.get("answer", ""),
                    "evidence": record.get("evidence", []),
                    "difficulty": record.get("difficulty", "medium"),
                    "scenario": record.get("scenario", "badcase_feedback"),
                    "tags": list(record.get("tags", [])) + ["badcase-feedback"],
                    "badcase_reasons": reasons,
                    "source": "badcase-collector",
                }
            )
    return {"stage": "P2-badcase-feedback", "summary": {"input_cases": len(records), "badcases": len(badcases)}, "badcases": badcases}


def save_badcase_report(report: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
