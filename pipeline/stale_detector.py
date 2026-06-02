"""Stale-case detector for EvalForge releases.

根据 benchmark/裁判结果识别过时题：如果样本长期过易、得分过高或缺少挑战性，
则进入 stale 队列，供后续增量替换。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


def detect_stale_cases(records: List[Dict[str, Any]], high_score_threshold: float = 0.9) -> Dict[str, Any]:
    stale: List[Dict[str, Any]] = []
    active: List[Dict[str, Any]] = []
    for record in records:
        score = float(record.get("model_score", record.get("final_score", 0.0)) or 0.0)
        difficulty = str(record.get("difficulty", ""))
        reasons = []
        if score >= high_score_threshold:
            reasons.append("score_too_high")
        if difficulty == "easy" and score >= 0.85:
            reasons.append("easy_case_saturated")
        item = dict(record)
        if reasons:
            item["stale_reasons"] = reasons
            item["stale_status"] = "stale_candidate"
            stale.append(item)
        else:
            item["stale_status"] = "active"
            active.append(item)
    return {
        "stage": "P2-stale-detection",
        "summary": {"total_cases": len(records), "stale_cases": len(stale), "active_cases": len(active)},
        "stale_cases": stale,
        "active_cases": active,
    }


def save_stale_report(report: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
