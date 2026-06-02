"""P1 stale policy based on cross-judge and MBE reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


# 功能：安全读取 JSON 文件。
def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


# 功能：按 case_id 查找 MBE 偏差结果。
def index_mbe_results(mbe_report: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {str(item.get("case_id", "")): item for item in mbe_report.get("results", [])}


# 功能：判断 cross-judge 样本是否已经饱和或失效。
def classify_stale_case(item: Dict[str, Any], mbe_item: Dict[str, Any] | None = None) -> List[str]:
    vote = item.get("vote_result", {})
    difficulty = str(vote.get("difficulty", "")).lower()
    mbe_score = float(vote.get("mbe_score", 0.0) or 0.0)
    risk_level = str(vote.get("risk_level", "")).lower()
    bias_type = str((mbe_item or {}).get("bias_type", ""))
    reasons: List[str] = []

    if item.get("status") == "pass" and difficulty == "easy" and mbe_score >= 0.8:
        reasons.append("easy_case_saturated")
    if bias_type == "domain_overestimate":
        reasons.append("mbe_domain_overestimate")
    if item.get("status") == "pass" and risk_level == "low" and mbe_score >= 0.9:
        reasons.append("low_discrimination")
    return reasons


# 功能：把 stale 样本转换为下一轮替换候选。
def build_replacement_candidate(item: Dict[str, Any], reasons: List[str]) -> Dict[str, Any]:
    return {
        "case_id": f"replacement-{item.get('case_id', '')}",
        "parent_case_id": item.get("case_id", ""),
        "question": item.get("question", ""),
        "answer": item.get("answer", ""),
        "difficulty": "hard",
        "scenario": "stale_replacement",
        "tags": ["stale-replacement"],
        "source": "stale-policy",
        "variant": "replacement_candidate",
        "replacement_reason": reasons,
    }


# 功能：从 cross-judge 和 MBE 报告构建 stale 检测结果。
def build_stale_policy_report(cross_report: Dict[str, Any], mbe_report: Dict[str, Any]) -> Dict[str, Any]:
    mbe_by_id = index_mbe_results(mbe_report)
    stale_cases: List[Dict[str, Any]] = []
    active_cases: List[Dict[str, Any]] = []
    replacements: List[Dict[str, Any]] = []

    for item in cross_report.get("results", []):
        reasons = classify_stale_case(item, mbe_by_id.get(str(item.get("case_id", ""))))
        updated = dict(item)
        if reasons:
            updated["stale_status"] = "stale_candidate"
            updated["stale_reasons"] = reasons
            stale_cases.append(updated)
            replacements.append(build_replacement_candidate(item, reasons))
        else:
            updated["stale_status"] = "active"
            active_cases.append(updated)

    return {
        "stage": "P1-stale-policy",
        "summary": {
            "total_cases": len(stale_cases) + len(active_cases),
            "stale_cases": len(stale_cases),
            "active_cases": len(active_cases),
            "replacement_candidates": len(replacements),
        },
        "stale_cases": stale_cases,
        "active_cases": active_cases,
        "replacement_candidates": replacements,
    }


# 功能：从文件路径直接构建 stale 检测报告。
def build_stale_policy_report_from_files(cross_report_path: Path, mbe_report_path: Path) -> Dict[str, Any]:
    return build_stale_policy_report(load_json(cross_report_path), load_json(mbe_report_path))
