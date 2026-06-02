"""Badcase 回流增强：把争议和低质样本转为下一轮候选。"""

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


# 功能：根据交叉标注分歧字段生成 badcase 类型。
def classify_cross_badcase(disputes: Dict[str, Any], status: str) -> str:
    if status == "reject":
        return "judge_reject"
    if disputes.get("answer_correct"):
        return "answer_correct_dispute"
    if disputes.get("ambiguous"):
        return "ambiguity_dispute"
    if disputes.get("category"):
        return "category_dispute"
    if disputes.get("difficulty"):
        return "difficulty_dispute"
    if disputes.get("quality_score"):
        return "score_gap_dispute"
    return "judge_review"


# 功能：根据 RAG 命中和 MRR 生成 badcase 类型。
def classify_rag_badcase(hit: Any, mrr: float) -> str:
    if not hit:
        return "rag_recall_miss"
    if mrr < 1.0:
        return "rag_rank_drop"
    return "rag_review"


# 功能：从交叉标注报告中提取争议样本。
def load_cross_judge_badcases(report_path: Path) -> List[Dict[str, Any]]:
    if not report_path.exists():
        return []
    report = json.loads(report_path.read_text(encoding="utf-8"))
    badcases = []
    for item in report.get("results", []):
        if item.get("status") != "pass":
            disputes = item.get("disputes", {})
            badcase_type = classify_cross_badcase(disputes, str(item.get("status", "")))
            badcases.append(
                {
                    "case_id": f"feedback-{item.get('case_id', '')}",
                    "parent_case_id": item.get("case_id", ""),
                    "question": item.get("question", ""),
                    "answer": item.get("answer", ""),
                    "evidence": [],
                    "difficulty": item.get("vote_result", {}).get("difficulty", "medium"),
                    "scenario": "badcase_feedback",
                    "tags": ["badcase-feedback", f"status-{item.get('status', '')}"],
                    "source": "cross-judge-feedback",
                    "variant": "feedback",
                    "badcase_type": badcase_type,
                    "feedback_reason": disputes,
                }
            )
    return badcases


# 功能：从 RAG 结果中提取未命中或低 MRR 样本。
def load_rag_badcases(result_path: Path, mrr_threshold: float = 1.0) -> List[Dict[str, Any]]:
    if not result_path.exists():
        return []
    badcases = []
    for raw in result_path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        try:
            item = json.loads(raw)
        except json.JSONDecodeError:
            continue
        mrr = float(item.get("mrr_contribution", 0.0) or 0.0)
        if not item.get("hit") or mrr < mrr_threshold:
            badcase_type = classify_rag_badcase(item.get("hit"), mrr)
            badcases.append(
                {
                    "case_id": f"rag-feedback-{item.get('sample_id', '')}",
                    "parent_case_id": str(item.get("query_id", "")),
                    "question": item.get("question", ""),
                    "answer": "",
                    "evidence": [],
                    "difficulty": "hard",
                    "scenario": "rag_badcase_feedback",
                    "tags": ["rag-badcase-feedback"],
                    "source": "rag-feedback",
                    "variant": "feedback",
                    "badcase_type": badcase_type,
                    "feedback_reason": {"hit": item.get("hit"), "mrr_contribution": mrr},
                }
            )
    return badcases


# 功能：从 MBE 报告中提取高估、低估或争议偏差样本。
def load_mbe_badcases(report_path: Path) -> List[Dict[str, Any]]:
    report = load_json(report_path)
    badcases = []
    for item in report.get("results", []):
        bias_type = str(item.get("bias_type", ""))
        if bias_type == "balanced":
            continue
        badcases.append(
            {
                "case_id": f"mbe-feedback-{item.get('case_id', '')}",
                "parent_case_id": item.get("case_id", ""),
                "question": item.get("question", ""),
                "answer": "",
                "evidence": [],
                "difficulty": item.get("difficulty", "medium"),
                "scenario": "mbe_bias_feedback",
                "tags": ["mbe-feedback", bias_type],
                "source": "mbe-feedback",
                "variant": "feedback",
                "badcase_type": bias_type,
                "feedback_reason": item.get("feedback_reason", {}),
            }
        )
    return badcases


# 功能：从 stale 报告中提取失效样本作为替换候选。
def load_stale_badcases(report_path: Path) -> List[Dict[str, Any]]:
    report = load_json(report_path)
    badcases = []
    for item in report.get("stale_cases", []):
        badcases.append(
            {
                "case_id": f"stale-feedback-{item.get('case_id', '')}",
                "parent_case_id": item.get("case_id", ""),
                "question": item.get("question", ""),
                "answer": item.get("answer", ""),
                "evidence": item.get("evidence", []),
                "difficulty": item.get("difficulty", "hard"),
                "scenario": "stale_case_feedback",
                "tags": ["stale-feedback"],
                "source": "stale-feedback",
                "variant": "replacement_candidate",
                "badcase_type": "stale_case",
                "feedback_reason": {"stale_reasons": item.get("stale_reasons", [])},
            }
        )
    return badcases


# 功能：根据 case_id 去重，保留首次进入回流池的候选。
def dedupe_feedback(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen: set[str] = set()
    deduped = []
    for item in records:
        case_id = str(item.get("case_id", ""))
        if case_id in seen:
            continue
        seen.add(case_id)
        deduped.append(item)
    return deduped


# 功能：生成下一轮回流候选 JSONL。
def build_feedback_candidates(root: Path, output_path: Path) -> Dict[str, Any]:
    cross_path = root / "reports" / "cross_judge_report.json"
    rag_path = root / "MyData" / "webfaq_500_test_hard_neg2000_top3_results.jsonl"
    mbe_path = root / "reports" / "mbe_report.json"
    stale_path = root / "reports" / "stale_report.json"
    records = dedupe_feedback(
        load_cross_judge_badcases(cross_path)
        + load_rag_badcases(rag_path)
        + load_mbe_badcases(mbe_path)
        + load_stale_badcases(stale_path)
    )
    save_jsonl(records, output_path)
    type_counts: Dict[str, int] = {}
    for item in records:
        badcase_type = str(item.get("badcase_type", "unknown"))
        type_counts[badcase_type] = type_counts.get(badcase_type, 0) + 1
    return {
        "stage": "P1-badcase-feedback-candidates",
        "summary": {"feedback_candidates": len(records), "type_counts": type_counts},
        "output_path": str(output_path),
    }


# 功能：保存回流报告。
def save_feedback_report(report: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
