"""LLM-as-Judge scorer for EvalForge candidate/release cases.

对样本的语义一致性、证据支撑、答案可判定性和难度合理性打分。
未配置 LLM 或在线请求失败时使用确定性规则 fallback，保证 P2 流程可离线运行。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parents[1]
RAG_SYS_DIR = ROOT_DIR / "RAG_Sys"
if str(RAG_SYS_DIR) not in sys.path:
    sys.path.insert(0, str(RAG_SYS_DIR))

try:  # pragma: no cover
    from llm_client import LLMConfigError, chat_json
except Exception:  # pragma: no cover
    LLMConfigError = RuntimeError
    chat_json = None


def _fallback_score(record: Dict[str, Any], error: str | None = None) -> Dict[str, Any]:
    question = str(record.get("question", "")).strip()
    answer = str(record.get("answer", "")).strip()
    evidence = record.get("evidence", [])
    evidence_ok = isinstance(evidence, list) and any(str(x).strip() for x in evidence)
    scores = {
        "semantic_consistency": 0.8 if question and answer else 0.2,
        "evidence_support": 0.85 if evidence_ok else 0.2,
        "judgeability": 0.8 if len(answer) >= 4 else 0.3,
        "difficulty_fit": 0.75 if record.get("difficulty") in {"easy", "medium", "hard", "adversarial"} else 0.4,
    }
    final_score = round(mean(scores.values()), 4)
    item: Dict[str, Any] = {
        "case_id": record.get("case_id", ""),
        "final_score": final_score,
        "scores": scores,
        "verdict": "pass" if final_score >= 0.7 else "review",
        "reason": "fallback rule score",
        "source": "rule-fallback",
    }
    if error:
        item["fallback_reason"] = error
    return item


def _normalize_judge_result(data: Any, record: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError(f"judge result is not an object: {type(data).__name__}")
    scores = data.get("scores", {})
    if not isinstance(scores, dict):
        scores = {}
    normalized_scores: Dict[str, float] = {}
    for key in ["semantic_consistency", "evidence_support", "judgeability", "difficulty_fit"]:
        raw = scores.get(key, data.get(key, 0.0))
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = 0.0
        normalized_scores[key] = min(1.0, max(0.0, value))
    if "final_score" in data:
        final_score = float(data["final_score"])
    else:
        final_score = mean(normalized_scores.values())
    verdict = str(data.get("verdict", "review")).strip().lower()
    if verdict not in {"pass", "review", "reject"}:
        verdict = "pass" if final_score >= 0.7 else "review"
    return {
        "case_id": record.get("case_id", ""),
        "final_score": round(min(1.0, max(0.0, final_score)), 4),
        "scores": normalized_scores,
        "verdict": verdict,
        "reason": str(data.get("reason", "")),
        "source": "llm-judge",
    }


def judge_case(record: Dict[str, Any], prefer_llm: bool = True) -> Dict[str, Any]:
    if not prefer_llm or chat_json is None:
        return _fallback_score(record)
    try:
        data = chat_json(
            [
                {
                    "role": "system",
                    "content": (
                        "你是严格的评测集质检专家。必须只输出一个 JSON 对象，不能输出 Markdown 或解释。"
                        "JSON schema: {\"scores\":{\"semantic_consistency\":0到1数字,"
                        "\"evidence_support\":0到1数字,\"judgeability\":0到1数字,"
                        "\"difficulty_fit\":0到1数字},\"final_score\":0到1数字,"
                        "\"verdict\":\"pass|review|reject\",\"reason\":\"简短中文理由\"}。"
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "请仅依据样本字段评分：semantic_consistency、evidence_support、judgeability、difficulty_fit。\n"
                        f"样本：{json.dumps(record, ensure_ascii=False)}"
                    ),
                },
            ],
            temperature=0.0,
            max_tokens=1200,
        )
        return _normalize_judge_result(data, record)
    except Exception as exc:
        return _fallback_score(record, error=str(exc)[:500])


def judge_records(records: List[Dict[str, Any]], prefer_llm: bool = True) -> Dict[str, Any]:
    results = [judge_case(record, prefer_llm=prefer_llm) for record in records]
    avg_score = round(mean([float(item["final_score"]) for item in results]), 4) if results else 0.0
    verdict_counts: Dict[str, int] = {}
    source_counts: Dict[str, int] = {}
    fallback_reasons: Dict[str, int] = {}
    for item in results:
        verdict_counts[item["verdict"]] = verdict_counts.get(item["verdict"], 0) + 1
        source = str(item.get("source", ""))
        source_counts[source] = source_counts.get(source, 0) + 1
        if item.get("fallback_reason"):
            reason = str(item["fallback_reason"])
            fallback_reasons[reason] = fallback_reasons.get(reason, 0) + 1
    summary: Dict[str, Any] = {
        "total_cases": len(records),
        "average_score": avg_score,
        "verdict_counts": verdict_counts,
        "source_counts": source_counts,
    }
    if fallback_reasons:
        summary["fallback_reasons"] = fallback_reasons
    return {
        "stage": "P2-llm-as-judge",
        "summary": summary,
        "results": results,
    }


def save_judge_report(report: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
