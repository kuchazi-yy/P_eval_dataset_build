"""MBE bias report for EvalForge cross-judge results."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List


# 功能：根据 MBE 分数、难度和争议状态判断样本偏差类型。
def classify_mbe_bias(item: Dict[str, Any]) -> str:
    vote = item.get("vote_result", {})
    mbe_score = float(vote.get("mbe_score", 0.0) or 0.0)
    difficulty = str(vote.get("difficulty", "")).lower()
    risk_level = str(vote.get("risk_level", "low")).lower()
    status = str(item.get("status", "pass")).lower()
    has_dispute = any(bool(value) for value in item.get("disputes", {}).values())

    if mbe_score >= 0.86 and difficulty in {"easy", "medium"} and status == "pass" and not has_dispute:
        return "domain_overestimate"
    if mbe_score <= 0.6 or risk_level == "high" or status == "reject":
        return "domain_underestimate"
    if has_dispute or status == "review":
        return "bias_review"
    return "balanced"


# 功能：把 MBE 偏差类型转成下一轮回流原因。
def build_mbe_reason(item: Dict[str, Any], bias_type: str) -> Dict[str, Any]:
    vote = item.get("vote_result", {})
    return {
        "bias_type": bias_type,
        "mbe_score": vote.get("mbe_score", 0.0),
        "risk_level": vote.get("risk_level", ""),
        "difficulty": vote.get("difficulty", ""),
        "status": item.get("status", ""),
    }


# 功能：从 cross_judge_report 构建 MBE 偏差统计报告。
def build_mbe_report(cross_report: Dict[str, Any]) -> Dict[str, Any]:
    results = cross_report.get("results", [])
    rows: List[Dict[str, Any]] = []
    counter: Counter[str] = Counter()

    for item in results:
        bias_type = classify_mbe_bias(item)
        counter[bias_type] += 1
        vote = item.get("vote_result", {})
        rows.append(
            {
                "case_id": item.get("case_id", ""),
                "question": item.get("question", ""),
                "bias_type": bias_type,
                "mbe_score": vote.get("mbe_score", 0.0),
                "risk_level": vote.get("risk_level", ""),
                "difficulty": vote.get("difficulty", ""),
                "status": item.get("status", ""),
                "feedback_reason": build_mbe_reason(item, bias_type),
            }
        )

    total = len(rows)
    return {
        "stage": "P1-mbe-bias-report",
        "summary": {
            "total_cases": total,
            "bias_counts": dict(counter),
            "overestimate_rate": round(counter["domain_overestimate"] / total, 4) if total else 0.0,
            "underestimate_rate": round(counter["domain_underestimate"] / total, 4) if total else 0.0,
            "review_rate": round(counter["bias_review"] / total, 4) if total else 0.0,
        },
        "results": rows,
    }


# 功能：读取 cross_judge_report 并生成 MBE 报告。
def build_mbe_report_from_file(cross_report_path: Path) -> Dict[str, Any]:
    if not cross_report_path.exists():
        return build_mbe_report({"results": []})
    return build_mbe_report(json.loads(cross_report_path.read_text(encoding="utf-8")))


# 功能：保存 MBE 偏差统计报告。
def save_mbe_report(report: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
